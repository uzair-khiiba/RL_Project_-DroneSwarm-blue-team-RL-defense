import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { CanvasError, createCanvas, joinSession } from "@github/copilot-sdk/extension";

const previewPath = fileURLToPath(new URL("./preview.html", import.meta.url));
const servers = new Map();

function startServer(instanceId) {
  const existing = servers.get(instanceId);
  if (existing) {
    return existing.starting;
  }

  const entry = { server: null, starting: null };
  servers.set(instanceId, entry);
  entry.starting = (async () => {
    let html;
    try {
      html = await readFile(previewPath);
    } catch {
      throw new CanvasError("preview_unavailable", "The CybORG preview file could not be loaded.");
    }

    const server = createServer((request, response) => {
      if (request.method !== "GET" || request.url !== "/") {
        response.writeHead(404);
        response.end("Not found");
        return;
      }

      response.writeHead(200, {
        "content-type": "text/html; charset=utf-8",
        "cache-control": "no-store",
      });
      response.end(html);
    });

    entry.server = server;
    return new Promise((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        server.removeListener("error", reject);
        const address = server.address();
        if (!address || typeof address === "string") {
          server.close();
          reject(new CanvasError("preview_server_unavailable", "Could not start the preview server."));
          return;
        }

        resolve(`http://127.0.0.1:${address.port}/`);
      });
    });
  })().catch((error) => {
    if (servers.get(instanceId) === entry) {
      servers.delete(instanceId);
    }
    if (error instanceof CanvasError) {
      throw error;
    }
    throw new CanvasError("preview_server_unavailable", "Could not start the preview server.");
  });
  return entry.starting;
}

const droneSwarmCanvas = createCanvas({
  id: "cyborg-drone-swarm-map",
  displayName: "CybORG DroneSwarm Preview",
  description: "Illustrates the CybORG DroneSwarm environment and where a blue-team RL policy would operate.",
  actions: [
    {
      name: "getScenarioSummary",
      description: "Get the verified scope and limitations of the DroneSwarm preview.",
      handler: () => ({
        scenario: "CybORG DroneSwarmScenarioGenerator",
        defaultDroneCount: 18,
        blueTeamActionsInScenario: [
          "RetakeControl",
          "RemoveOtherSessions",
          "BlockTraffic",
          "AllowTraffic",
          "Sleep",
        ],
        previewStatus: "Illustrative only; not connected to a running CybORG environment.",
        policyScope:
          "The proposed project may train one blue-team policy for a selected blue agent; confirm scenario and wrapper details before implementation.",
      }),
    },
  ],
  open: async ({ instanceId }) => ({
    url: await startServer(instanceId),
    title: "Where the blue-team RL agent works",
    status: "Illustrative DroneSwarm environment preview",
  }),
  onClose: async ({ instanceId }) => {
    const active = servers.get(instanceId);
    if (!active) {
      return;
    }

    servers.delete(instanceId);
    try {
      await active.starting;
    } catch {
      return;
    }
    await new Promise((resolve, reject) => {
      active.server.close((error) => (error ? reject(error) : resolve()));
    });
  },
});

await joinSession({ canvases: [droneSwarmCanvas] });
