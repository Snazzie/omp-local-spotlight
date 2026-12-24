import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { orderedSettings } from "@oh-my-pi/pi-coding-agent/config/all-settings";
import { lookup, register } from "@oh-my-pi/pi-coding-agent/config/registry";
import { isSettingsInitialized } from "@oh-my-pi/pi-coding-agent/config/settings";

const LOCAL_ORIGIN = "http://127.0.0.1:8791";
/** A separate port, so a session set to rank locally can never reach a cloud model. */
const CLOUD_ORIGIN = "http://127.0.0.1:8792";
/** Path under a model's base URL, for the omp model APIs that take the plain System One request. */
const SYSTEM_ONE_PATHS: Record<string, string> = {
	typesafe: "/v1/systemone",
	"nace-systemone": "/v1/systemone",
	"ollama-systemone": "/v1/systemone",
	"subq-systemone": "/v1/systemone",
	"liquid-systemone": "/decisions/v1/systemone",
	"openrouter-decisions": "/decisions",
};
/** Their base URL may name the chat endpoint, which ends in the version System One adds itself. */
const VERSIONED_BASE_APIS = ["ollama-systemone", "subq-systemone"];
const STATUS = "local-spotlight";
const SESSION_URL = Symbol.for("omp-local-spotlight.session-url");
/** Loading can stall answers for a while; longer silence means no server is there. */
const SILENCE_MS = 60_000;
const READY_TIMEOUT_MS = 30 * 60_000;
const PYTHON = path.join(import.meta.dir, ".venv", ...(process.platform === "win32" ? ["Scripts", "python.exe"] : ["bin", "python"]));
const LOG = path.join(os.homedir(), ".omp", "agent", "local-spotlight.log");
const SETTING = "local-spotlight-ranking.enabled";
const PREFERRED_SETTING = "local-spotlight-ranking.preferredUrl";
const MODEL_SETTING = "local-spotlight-ranking.model";
const LOCAL_MODELS = [
	{ value: "qwen3-1.7b", label: "Qwen3 1.7B", description: "Fewest new tokens in the omp benchmark; 3.4 GB download, 3.6 GB of GPU memory" },
	{ value: "granite-4.0-1b", label: "Granite 4.0 1B", description: "Finds slightly more of the relevant lines, but slower; 3.3 GB download, 3.4 GB of GPU memory" },
	{ value: "qwen3.5-0.8b", label: "Qwen3.5 0.8B", description: "Misses more lines; 1.7 GB download, 2 GB of GPU memory" },
];
const isLocal = (model: string) => LOCAL_MODELS.some(({ value }) => value === model);

/**
 * The choices /settings offers: the local models, then what the signed-in providers offer now. The
 * registered setting holds this same array, so it is kept on globalThis for when a reload replaces
 * this module but not the setting.
 */
const MODEL_OPTIONS = Symbol.for("omp-local-spotlight.model-options");
const kept = globalThis as { [MODEL_OPTIONS]?: typeof LOCAL_MODELS };
const modelOptions = (kept[MODEL_OPTIONS] ??= [...LOCAL_MODELS]);

/** Extensions load again on reload and in subagents, and a second registration throws. */
const cfgEnabled =
	lookup(SETTING) ??
	register({
		id: SETTING,
		type: "boolean",
		default: false,
		ui: {
			tab: "tools",
			label: "Local Spotlight Ranking",
			description:
				"Rank tool output with the model chosen below instead of Stencil Cloud. With a local model, all sessions share one server, which holds 2 to 3.6 GB of GPU memory. Off, omp's Spotlight sends tool output to Stencil Cloud if Spotlight Experiment is on",
		},
	});

const cfgPreferred =
	lookup(PREFERRED_SETTING) ??
	register({
		id: PREFERRED_SETTING,
		type: "string",
		default: "",
		ui: {
			tab: "tools",
			label: "Local Spotlight Ranking: Preferred Server",
			description:
				"Address of a faster machine on your network running this plugin's server, such as 192.168.1.20. This PC does the ranking when it does not answer. Plain http sends tool output unencrypted, so use it only on a network you trust. Empty uses this PC",
		},
	});

const cfgModel =
	lookup(MODEL_SETTING) ??
	register({
		id: MODEL_SETTING,
		type: "string",
		default: LOCAL_MODELS[0].value,
		ui: {
			tab: "tools",
			label: "Local Spotlight Ranking: Model",
			description:
				"Model that ranks tool output. A new local model is downloaded the first time. Cloud models come from the providers you are signed in to and receive your tool output. Switching between local and cloud needs an omp restart",
			options: modelOptions,
		},
	});
const cfgSpotlightUrl = lookup("spotlight.url")!;
const cfgSpotlight = lookup("spotlight.experiment.enabled")!;

/** omp's settings panel draws this cached list, which only collects built-in settings. */
const panelSettings = orderedSettings();
for (const setting of [cfgEnabled, cfgModel, cfgPreferred]) if (!panelSettings.includes(setting)) panelSettings.push(setting);

let starting: Promise<void> | undefined;
let applied: string | undefined;
/** Bumped by every on/off change, so a launch it supersedes stops waiting. */
let generation = 0;
/** The preferred machine that answered last, when there is one. */
let servedBy: string | null = null;
/** The model the running server was started with; absent from servers before the choice existed. */
let runningModel: string | null = null;
/**
 * The server is replaced only when this session just started or changed the setting. Checking every
 * turn would let two sessions with different settings keep restarting each other's server.
 */
let modelUnchecked = true;
let mode: "local" | "cloud" | "stencil" | "off" = "off";
let waitsForNextSession = false;

type Settings = ExtensionAPI["pi"]["settings"];
type Registry = ExtensionContext["modelRegistry"];

function cloudModels(registry: Registry) {
	return registry.getAvailable("judge").filter(({ api }) => Object.hasOwn(SYSTEM_ONE_PATHS, api));
}

function offerCloudModels(registry: Registry): void {
	const cloud = cloudModels(registry).map(({ provider, id, name, baseUrl }) => ({
		value: `${provider}/${id}`,
		label: `${name} (${provider})`,
		description: `Not private: sends tool output to ${new URL(baseUrl).host}`,
	}));
	modelOptions.splice(0, modelOptions.length, ...LOCAL_MODELS, ...cloud);
}

/** The endpoint and key of a PROVIDER/ID choice, from omp's own list of what that provider offers. */
async function resolveCloud(choice: string, registry: Registry): Promise<{ url: string; key: string }> {
	const provider = choice.split("/", 1)[0];
	const find = () => cloudModels(registry).find(model => `${model.provider}/${model.id}` === choice);
	let model = find();
	if (!model) {
		await registry.refreshProvider(provider);
		model = find();
	}
	const key = model && (await registry.getApiKey(model));
	if (!model || !key) throw new Error(`${choice} is not offered to you; sign in to its provider with /login or choose another model`);
	const base = VERSIONED_BASE_APIS.includes(model.api) ? model.baseUrl.replace(/\/(?:v1|api)$/, "") : model.baseUrl;
	return { url: `${base}${SYSTEM_ONE_PATHS[model.api]}`, key };
}

/**
 * omp fixes a session's ranking URL when it starts, so a session that began on Stencil would keep
 * sending there after switching to local. The same goes for switching between a local and a cloud
 * model. Spotlight stays off in such a session. The URL is kept
 * on globalThis because a reload replaces this module but not omp's client.
 */
function applyEnvironment({ on, cloud, origin }: Choice, settings: Settings): void {
	const url = on ? `${origin}/v1/spotlight` : String(cfgSpotlightUrl.default);
	process.env.STENCIL_SPOTLIGHT_URL = url;
	if (on) process.env.PI_SPOTLIGHT_EXPERIMENT = "1";
	else delete process.env.PI_SPOTLIGHT_EXPERIMENT;
	const wanted = cfgSpotlight.get(settings) === true;
	const shared = globalThis as { [SESSION_URL]?: string };
	shared[SESSION_URL] ??= wanted ? url : "none";
	waitsForNextSession = wanted && shared[SESSION_URL] !== url;
	if (waitsForNextSession) process.env.PI_SPOTLIGHT_EXPERIMENT = "0";
	mode = on ? (cloud ? "cloud" : "local") : wanted ? "stencil" : "off";
}

function label(detail?: string): string {
	const note = waitsForNextSession ? "from next session" : detail;
	return `spotlight-ranking: ${mode}${note ? ` (${note})` : ""}`;
}

/** "ready", the server's own progress word while it loads, or undefined when nothing answers. */
async function serverState(origin: string): Promise<string | undefined> {
	try {
		const response = await fetch(`${origin}/v1/spotlight`, { signal: AbortSignal.timeout(2_000) });
		servedBy = response.headers.get("x-served-by");
		runningModel = response.headers.get("x-model");
		return response.status === 204 ? "ready" : (await response.json()).error;
	} catch {
		return undefined;
	}
}

function run(command: string, args: string[], detached: boolean, env: Record<string, string> = {}) {
	const log = fs.openSync(LOG, "a");
	const child = spawn(command, args, { cwd: import.meta.dir, detached, windowsHide: true, stdio: ["ignore", log, log], env: { ...process.env, ...env } });
	fs.closeSync(log);
	const exited = new Promise<number | string>(resolve => {
		child.once("error", error => resolve(error.message));
		child.once("exit", code => resolve(code ?? "killed"));
	});
	return { child, exited };
}

async function sendPreferred(preferred: string): Promise<void> {
	const response = await fetch(`${LOCAL_ORIGIN}/prefer`, {
		method: "POST",
		headers: { "x-local-spotlight": "1" },
		body: JSON.stringify(preferred || null),
		signal: AbortSignal.timeout(2_000),
	}).catch(() => undefined);
	if (response?.status === 400) throw new Error((await response.json()).message);
}

async function launch(
	{ preferred, model, cloud, origin }: Choice,
	mayReplace: boolean,
	show: (detail: string) => void,
	registry: Registry,
): Promise<void> {
	const mine = generation;
	let found = await serverState(origin);
	if (found && mayReplace && runningModel !== model) {
		await stop(origin);
		found = await serverState(origin);
	}
	if (found && !cloud) {
		await sendPreferred(preferred);
		found = await serverState(origin);
	}
	if (found === "ready") return;
	if (found) return waitUntilReady(origin, mine, show);
	const endpoint = cloud ? await resolveCloud(model, registry) : undefined;
	if (!fs.existsSync(PYTHON)) {
		show("installing");
		const result = await run("uv", ["sync"], false).exited;
		if (result !== 0) throw new Error(`uv sync failed (${result}); see ${LOG}`);
	}
	if (mine !== generation) return;
	show("loading");
	fs.writeFileSync(LOG, "");
	const args = ["server.py", `--model=${model}`];
	if (preferred) args.push(`--prefer=${preferred}`);
	if (endpoint) args.push(`--cloud-url=${endpoint.url}`);
	const { child, exited } = run(PYTHON, args, true, endpoint && { RANKING_API_KEY: endpoint.key });
	child.unref();
	let exit: number | string | undefined;
	void exited.then(result => {
		exit = result;
	});
	await waitUntilReady(origin, mine, show, () => exit);
}

async function waitUntilReady(
	origin: string,
	mine: number,
	show: (detail: string) => void,
	exitOf: () => number | string | undefined = () => undefined,
): Promise<void> {
	let deadline = Date.now() + READY_TIMEOUT_MS;
	let last: string | undefined;
	let silentSince = Date.now();
	while (Date.now() < deadline) {
		if (mine !== generation) return;
		const state = await serverState(origin);
		if (state === "ready") return;
		if (state) {
			show(state);
			silentSince = Date.now();
			if (state !== last) deadline = silentSince + READY_TIMEOUT_MS;
			last = state;
		} else if (Date.now() - silentSince > SILENCE_MS) {
			throw new Error(`ranking server is not answering (exit ${exitOf() ?? "unknown"}); see ${LOG}`);
		}
		await Bun.sleep(500);
	}
	throw new Error(`ranking server was not ready in time; see ${LOG}`);
}

function start(chosen: Choice, ctx: ExtensionContext): Promise<void> {
	const show = (detail?: string) => ctx.hasUI && ctx.ui.setStatus(STATUS, label(detail));
	const mine = generation;
	const mayReplace = ctx.hasUI && modelUnchecked;
	if (!starting && ctx.hasUI) modelUnchecked = false;
	starting ??= launch(chosen, mayReplace, show, ctx.modelRegistry).finally(() => {
		if (mine === generation) starting = undefined;
	});
	return starting.then(
		() => {
			if (mine === generation) show(servedBy ? `via ${servedBy}` : undefined);
		},
		error => {
			if (mine !== generation) return;
			show("failed");
			if (ctx.hasUI) ctx.ui.notify(`Local Spotlight Ranking: ${error.message}`, "error");
		},
	);
}

async function stop(origin: string): Promise<void> {
	await fetch(`${origin}/shutdown`, {
		method: "POST",
		headers: { "x-local-spotlight": "1" },
		signal: AbortSignal.timeout(5_000),
	}).catch(() => {});
	for (let i = 0; i < 50 && (await serverState(origin)); i++) await Bun.sleep(100);
}

function choice(settings: Settings) {
	const on = cfgEnabled.get(settings) === true;
	const model = String(cfgModel.get(settings));
	const cloud = !isLocal(model);
	const preferred = cloud ? "" : String(cfgPreferred.get(settings) ?? "").trim();
	return { on, preferred, model, cloud, origin: cloud ? CLOUD_ORIGIN : LOCAL_ORIGIN, key: on ? `${model} ${preferred}` : "stencil" };
}
type Choice = ReturnType<typeof choice>;

async function apply(settings: Settings, ctx: ExtensionContext): Promise<void> {
	const chosen = choice(settings);
	const { on, key } = chosen;
	applyEnvironment(chosen, settings);
	if (key !== applied) {
		applied = key;
		modelUnchecked = true;
		generation++;
		starting = undefined;
		if (!on) await Promise.all([LOCAL_ORIGIN, CLOUD_ORIGIN].map(stop));
		if (ctx.hasUI && mode === "stencil") {
			ctx.ui.notify("Stencil ranking sends tool output, your task and commands to Stencil Cloud.", "warning");
		}
		if (ctx.hasUI && mode === "cloud") {
			ctx.ui.notify(`${chosen.model} ranking sends tool output, your task and commands to that provider.`, "warning");
		}
		if (ctx.hasUI && waitsForNextSession) {
			ctx.ui.notify("Restart omp to use this ranking. Until then this session ranks nothing.", "info");
		}
	}
	if (on) void start(chosen, ctx);
	else if (ctx.hasUI) ctx.ui.setStatus(STATUS, label());
}

export default function localSpotlightRanking(pi: ExtensionAPI): void {
	// `omp plugin install` loads extensions to validate them, before any settings exist.
	if (!isSettingsInitialized()) return;
	const settings = pi.pi.settings;
	const isOn = () => cfgEnabled.get(settings) === true;
	let unlisten: (() => void)[] = [];
	const stopListening = () => {
		for (const stopOne of unlisten) stopOne();
		unlisten = [];
	};

	const initial = choice(settings);
	applied = initial.key;
	applyEnvironment(initial, settings);

	pi.on("session_start", (_event, ctx) => {
		stopListening();
		offerCloudModels(ctx.modelRegistry);
		if (ctx.hasUI) unlisten = [cfgEnabled, cfgModel, cfgPreferred].map(setting => setting.listen(settings, () => apply(settings, ctx)));
		void apply(settings, ctx);
	});
	pi.on("session_shutdown", stopListening);
	pi.on("turn_start", (_event, ctx) => void apply(settings, ctx));

	pi.registerCommand("local-spotlight-ranking", {
		description: "Rank tool output with your chosen model: on, off, status or a model name",
		getArgumentCompletions: prefix =>
			["on", "off", "status", ...modelOptions.map(({ value }) => value)].filter(value => value.startsWith(prefix)).map(value => ({ value, label: value })),
		handler: async (args, ctx) => {
			const action = args.trim().toLowerCase() || "status";
			offerCloudModels(ctx.modelRegistry);
			const model = modelOptions.find(({ value }) => value.toLowerCase() === action)?.value;
			if (action === "on" || action === "off") {
				cfgEnabled.set(settings, action === "on");
				await apply(settings, ctx);
				ctx.ui.notify(`Local Spotlight Ranking ${isOn() ? "on" : "off"}.`, "info");
			} else if (model) {
				cfgModel.set(settings, model);
				await apply(settings, ctx);
				ctx.ui.notify(`Local Spotlight Ranking model: ${model}${isOn() ? "" : " (ranking is off)"}.`, "info");
			} else if (action === "status") {
				const server = (await serverState(choice(settings).origin)) ?? "not running";
				ctx.ui.notify(`Local Spotlight Ranking is ${isOn() ? "on" : "off"} with ${cfgModel.get(settings)}; server ${server}${runningModel ? ` (${runningModel})` : ""}${servedBy ? ` via ${servedBy}` : ""}.`, "info");
			} else {
				ctx.ui.notify(`Usage: /local-spotlight-ranking on|off|status|MODEL, where MODEL is ${LOCAL_MODELS.map(({ value }) => value).join(", ")} or a cloud model listed in /settings, such as opencode-go/jev-1.16`, "warning");
			}
		},
	});
}
