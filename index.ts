import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { orderedSettings } from "@oh-my-pi/pi-coding-agent/config/all-settings";
import { lookup, register } from "@oh-my-pi/pi-coding-agent/config/registry";
import { isSettingsInitialized } from "@oh-my-pi/pi-coding-agent/config/settings";

const ORIGIN = "http://127.0.0.1:8791";
const URL = `${ORIGIN}/v1/spotlight`;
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
const MODELS = ["granite-4.0-1b", "qwen3.5-0.8b"];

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
				"Rank tool output with a local model instead of Stencil Cloud. All sessions share one server, which holds 2 to 3.5 GB of GPU memory. Off, omp's Spotlight sends tool output to Stencil Cloud if Spotlight Experiment is on",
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
		type: "enum",
		values: MODELS,
		default: MODELS[0],
		ui: {
			tab: "tools",
			label: "Local Spotlight Ranking: Model",
			description: "Model that ranks tool output. Changing it restarts the server and downloads the model the first time",
			options: [
				{ value: "granite-4.0-1b", label: "Granite 4.0 1B", description: "Finds the relevant lines most often; 3.3 GB download, 3.4 GB of GPU memory" },
				{ value: "qwen3.5-0.8b", label: "Qwen3.5 0.8B", description: "Misses more lines; 1.7 GB download, 2 GB of GPU memory" },
			],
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
let mode: "local" | "stencil" | "off" = "off";
let waitsForNextSession = false;

type Settings = ExtensionAPI["pi"]["settings"];

/**
 * omp fixes a session's ranking URL when it starts, so a session that began on Stencil would keep
 * sending there after switching to local. Spotlight stays off in such a session. The URL is kept
 * on globalThis because a reload replaces this module but not omp's client.
 */
function applyEnvironment(on: boolean, settings: Settings): void {
	const url = on ? URL : String(cfgSpotlightUrl.default);
	process.env.STENCIL_SPOTLIGHT_URL = url;
	if (on) process.env.PI_SPOTLIGHT_EXPERIMENT = "1";
	else delete process.env.PI_SPOTLIGHT_EXPERIMENT;
	const wanted = cfgSpotlight.get(settings) === true;
	const shared = globalThis as { [SESSION_URL]?: string };
	shared[SESSION_URL] ??= wanted ? url : "none";
	waitsForNextSession = wanted && shared[SESSION_URL] !== url;
	if (waitsForNextSession) process.env.PI_SPOTLIGHT_EXPERIMENT = "0";
	mode = on ? "local" : wanted ? "stencil" : "off";
}

function label(detail?: string): string {
	const note = waitsForNextSession ? "from next session" : detail;
	return `spotlight-ranking: ${mode}${note ? ` (${note})` : ""}`;
}

/** "ready", the server's own progress word while it loads, or undefined when nothing answers. */
async function serverState(): Promise<string | undefined> {
	try {
		const response = await fetch(URL, { signal: AbortSignal.timeout(2_000) });
		servedBy = response.headers.get("x-served-by");
		runningModel = response.headers.get("x-model");
		return response.status === 204 ? "ready" : (await response.json()).error;
	} catch {
		return undefined;
	}
}

function run(command: string, args: string[], detached: boolean) {
	const log = fs.openSync(LOG, "a");
	const child = spawn(command, args, { cwd: import.meta.dir, detached, windowsHide: true, stdio: ["ignore", log, log] });
	fs.closeSync(log);
	const exited = new Promise<number | string>(resolve => {
		child.once("error", error => resolve(error.message));
		child.once("exit", code => resolve(code ?? "killed"));
	});
	return { child, exited };
}

async function sendPreferred(preferred: string): Promise<void> {
	const response = await fetch(`${ORIGIN}/prefer`, {
		method: "POST",
		headers: { "x-local-spotlight": "1" },
		body: JSON.stringify(preferred || null),
		signal: AbortSignal.timeout(2_000),
	}).catch(() => undefined);
	if (response?.status === 400) throw new Error((await response.json()).message);
}

async function launch({ preferred, model }: Choice, mayReplace: boolean, show: (detail: string) => void): Promise<void> {
	const mine = generation;
	let found = await serverState();
	if (found && mayReplace && runningModel !== model) {
		await stop();
		found = await serverState();
	}
	if (found) {
		await sendPreferred(preferred);
		found = await serverState();
	}
	if (found === "ready") return;
	if (found) return waitUntilReady(mine, show);
	if (!fs.existsSync(PYTHON)) {
		show("installing");
		const result = await run("uv", ["sync"], false).exited;
		if (result !== 0) throw new Error(`uv sync failed (${result}); see ${LOG}`);
	}
	if (mine !== generation) return;
	show("loading");
	fs.writeFileSync(LOG, "");
	const { child, exited } = run(PYTHON, ["server.py", `--model=${model}`, ...(preferred ? [`--prefer=${preferred}`] : [])], true);
	child.unref();
	let exit: number | string | undefined;
	void exited.then(result => {
		exit = result;
	});
	await waitUntilReady(mine, show, () => exit);
}

async function waitUntilReady(
	mine: number,
	show: (detail: string) => void,
	exitOf: () => number | string | undefined = () => undefined,
): Promise<void> {
	let deadline = Date.now() + READY_TIMEOUT_MS;
	let last: string | undefined;
	let silentSince = Date.now();
	while (Date.now() < deadline) {
		if (mine !== generation) return;
		const state = await serverState();
		if (state === "ready") return;
		if (state) {
			show(state);
			silentSince = Date.now();
			if (state !== last) deadline = silentSince + READY_TIMEOUT_MS;
			last = state;
		} else if (Date.now() - silentSince > SILENCE_MS) {
			throw new Error(`local server is not answering (exit ${exitOf() ?? "unknown"}); see ${LOG}`);
		}
		await Bun.sleep(500);
	}
	throw new Error(`local server was not ready in time; see ${LOG}`);
}

function start(chosen: Choice, ctx: ExtensionContext): Promise<void> {
	const show = (detail?: string) => ctx.hasUI && ctx.ui.setStatus(STATUS, label(detail));
	const mine = generation;
	const mayReplace = ctx.hasUI && modelUnchecked;
	if (!starting && ctx.hasUI) modelUnchecked = false;
	starting ??= launch(chosen, mayReplace, show).finally(() => {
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

async function stop(): Promise<void> {
	await fetch(`${ORIGIN}/shutdown`, {
		method: "POST",
		headers: { "x-local-spotlight": "1" },
		signal: AbortSignal.timeout(5_000),
	}).catch(() => {});
	for (let i = 0; i < 50 && (await serverState()); i++) await Bun.sleep(100);
}

function choice(settings: Settings) {
	const on = cfgEnabled.get(settings) === true;
	const preferred = String(cfgPreferred.get(settings) ?? "").trim();
	const model = String(cfgModel.get(settings));
	return { on, preferred, model, key: on ? `local ${model} ${preferred}` : "stencil" };
}
type Choice = ReturnType<typeof choice>;

async function apply(settings: Settings, ctx: ExtensionContext): Promise<void> {
	const chosen = choice(settings);
	const { on, key } = chosen;
	applyEnvironment(on, settings);
	if (key !== applied) {
		applied = key;
		modelUnchecked = true;
		generation++;
		starting = undefined;
		if (!on) await stop();
		if (ctx.hasUI && mode === "stencil") {
			ctx.ui.notify("Stencil ranking sends tool output, your task and commands to Stencil Cloud.", "warning");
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

	applied = choice(settings).key;
	applyEnvironment(isOn(), settings);

	pi.on("session_start", (_event, ctx) => {
		stopListening();
		if (ctx.hasUI) unlisten = [cfgEnabled, cfgModel, cfgPreferred].map(setting => setting.listen(settings, () => apply(settings, ctx)));
		void apply(settings, ctx);
	});
	pi.on("session_shutdown", stopListening);
	pi.on("turn_start", (_event, ctx) => void apply(settings, ctx));

	pi.registerCommand("local-spotlight-ranking", {
		description: "Rank tool output with a local model: on, off, status or a model name",
		getArgumentCompletions: prefix =>
			["on", "off", "status", ...MODELS].filter(value => value.startsWith(prefix)).map(value => ({ value, label: value })),
		handler: async (args, ctx) => {
			const action = args.trim().toLowerCase() || "status";
			if (action === "on" || action === "off") {
				cfgEnabled.set(settings, action === "on");
				await apply(settings, ctx);
				ctx.ui.notify(`Local Spotlight Ranking ${isOn() ? "on" : "off"}.`, "info");
			} else if (MODELS.includes(action)) {
				cfgModel.set(settings, action);
				await apply(settings, ctx);
				ctx.ui.notify(`Local Spotlight Ranking model: ${action}${isOn() ? "" : " (ranking is off)"}.`, "info");
			} else if (action === "status") {
				const server = (await serverState()) ?? "not running";
				ctx.ui.notify(`Local Spotlight Ranking is ${isOn() ? "on" : "off"} with ${cfgModel.get(settings)}; server ${server}${runningModel ? ` (${runningModel})` : ""}${servedBy ? ` via ${servedBy}` : ""}.`, "info");
			} else {
				ctx.ui.notify(`Usage: /local-spotlight-ranking on|off|status|${MODELS.join("|")}`, "warning");
			}
		},
	});
}
