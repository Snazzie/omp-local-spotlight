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
/** Loading can stall answers for a while; longer silence means no server is there. */
const SILENCE_MS = 60_000;
const READY_TIMEOUT_MS = 30 * 60_000;
const PYTHON = path.join(import.meta.dir, ".venv", ...(process.platform === "win32" ? ["Scripts", "python.exe"] : ["bin", "python"]));
const LOG = path.join(os.homedir(), ".omp", "agent", "local-spotlight.log");
const SETTING = "localSpotlight.enabled";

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
				"Rank tool output with a local Qwen model instead of Stencil Cloud. All sessions share one server, which holds about 3 GB of NVIDIA GPU memory. Off, nothing calls Spotlight",
		},
	});

/** omp's settings panel draws this cached list, which only collects built-in settings. */
const panelSettings = orderedSettings();
if (!panelSettings.includes(cfgEnabled)) panelSettings.push(cfgEnabled);

let starting: Promise<void> | undefined;
let applied: boolean | undefined;
/** Bumped by every on/off change, so a launch it supersedes stops waiting. */
let generation = 0;
/** omp decides at session start whether a session uses Spotlight at all. */
let sessionUsesSpotlight = false;

/** Off disables Spotlight rather than restoring the default URL, which is Stencil Cloud. */
function applyEnvironment(on: boolean): void {
	process.env.STENCIL_SPOTLIGHT_URL = URL;
	process.env.PI_SPOTLIGHT_EXPERIMENT = on ? "1" : "0";
}

/** "ready", the server's own progress word while it loads, or undefined when nothing answers. */
async function serverState(): Promise<string | undefined> {
	try {
		const response = await fetch(URL, { signal: AbortSignal.timeout(1_000) });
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

async function launch(show: (text: string) => void): Promise<void> {
	const mine = generation;
	const found = await serverState();
	if (found === "ready") return;
	if (found) return waitUntilReady(mine, show);
	if (!fs.existsSync(PYTHON)) {
		show("spotlight: installing");
		const result = await run("uv", ["sync"], false).exited;
		if (result !== 0) throw new Error(`uv sync failed (${result}); see ${LOG}`);
	}
	if (mine !== generation) return;
	show("spotlight: loading");
	fs.writeFileSync(LOG, "");
	const { child, exited } = run(PYTHON, ["server.py"], true);
	child.unref();
	let exit: number | string | undefined;
	void exited.then(result => {
		exit = result;
	});
	await waitUntilReady(mine, show, () => exit);
}

async function waitUntilReady(
	mine: number,
	show: (text: string) => void,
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
			show(`spotlight: ${state}`);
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

function start(ctx: ExtensionContext): Promise<void> {
	const show = (text: string) => ctx.hasUI && ctx.ui.setStatus(STATUS, text);
	const mine = generation;
	starting ??= launch(show).finally(() => {
		if (mine === generation) starting = undefined;
	});
	return starting.then(
		() => {
			if (mine === generation) show("spotlight: local");
		},
		error => {
			if (mine !== generation) return;
			show("spotlight: failed");
			if (ctx.hasUI) ctx.ui.notify(`Local Spotlight: ${error.message}`, "error");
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

async function apply(on: boolean, ctx: ExtensionContext): Promise<void> {
	if (on !== applied) {
		applied = on;
		applyEnvironment(on);
		generation++;
		starting = undefined;
		if (!on) await stop();
		else if (!sessionUsesSpotlight && ctx.hasUI) {
			ctx.ui.notify("This session started without Spotlight, so Local Spotlight applies from your next omp session.", "info");
		}
	}
	if (on) void start(ctx);
	else if (ctx.hasUI) ctx.ui.setStatus(STATUS, "spotlight: off");
}

export default function localSpotlight(pi: ExtensionAPI): void {
	// `omp plugin install` loads extensions to validate them, before any settings exist.
	if (!isSettingsInitialized()) return;
	const settings = pi.pi.settings;
	const isOn = () => cfgEnabled.get(settings) === true;
	let unlisten: (() => void) | undefined;

	applied = isOn();
	sessionUsesSpotlight = applied;
	applyEnvironment(applied);

	pi.on("session_start", (_event, ctx) => {
		unlisten?.();
		unlisten = ctx.hasUI ? cfgEnabled.listen(settings, () => apply(isOn(), ctx)) : undefined;
		void apply(isOn(), ctx);
	});
	pi.on("session_shutdown", () => unlisten?.());
	pi.on("turn_start", (_event, ctx) => void apply(isOn(), ctx));

	pi.registerCommand("local-spotlight", {
		description: "Rank tool output with a local model: on, off or status",
		getArgumentCompletions: prefix =>
			["on", "off", "status"].filter(value => value.startsWith(prefix)).map(value => ({ value, label: value })),
		handler: async (args, ctx) => {
			const action = args.trim().toLowerCase() || "status";
			if (action === "on" || action === "off") {
				cfgEnabled.set(settings, action === "on");
				await apply(isOn(), ctx);
				ctx.ui.notify(`Local Spotlight ${isOn() ? "on" : "off"}.`, "info");
			} else if (action === "status") {
				const server = (await serverState()) ?? "not running";
				ctx.ui.notify(`Local Spotlight is ${isOn() ? "on" : "off"}; server ${server}.`, "info");
			} else {
				ctx.ui.notify("Usage: /local-spotlight on|off|status", "warning");
			}
		},
	});
}
