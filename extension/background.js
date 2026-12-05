const WS_URL = "ws://localhost:8000/ws/extension";
let ws = null;
let captureInterval = null;
let reconnectTimer = null;
let isStreaming = false;
let targetTabId = null;

// ── Continuous streaming (Objective 1) ──────────────────────
function clearReconnectTimer() {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

function connectWS() {
  if (!isStreaming) return;
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }

  clearReconnectTimer();
  const socket = new WebSocket(WS_URL);
  ws = socket;

  socket.onopen = () => {
    console.log("WebSocket connected to backend");
  };

  socket.onclose = () => {
    if (ws === socket) {
      ws = null;
    }
    if (isStreaming) {
      console.log("WS closed unexpectedly — reconnecting in 3s");
      clearReconnectTimer();
      reconnectTimer = setTimeout(connectWS, 3000);
    } else {
      console.log("WS closed after STOP — reconnect cancelled");
    }
  };

  socket.onerror = (e) => {
    console.error("WS error:", e);
  };
}

function isDashboardUrl(url) {
  return Boolean(
    url && (url.includes("localhost:8000") || url.includes("127.0.0.1:8000"))
  );
}

async function captureAndSend() {
  if (!isStreaming) return;
  try {
    let windowId = null;
    if (targetTabId !== null) {
      try {
        const targetTab = await chrome.tabs.get(targetTabId);
        if (targetTab && targetTab.active && !isDashboardUrl(targetTab.url)) {
          windowId = targetTab.windowId;
        }
      } catch (err) {
        targetTabId = null;
      }
    }

    if (windowId === null) {
      const tabs = await chrome.tabs.query({ active: true });
      const carTab = tabs.find((t) => t.url && !isDashboardUrl(t.url));
      if (carTab) {
        targetTabId = carTab.id;
        windowId = carTab.windowId;
      } else {
        return; // Prevent infinite mirroring loop when only dashboard is active
      }
    }

    const dataUrl = await chrome.tabs.captureVisibleTab(windowId, {
      format: "jpeg",
      quality: 85,
    });

    if (isStreaming && ws?.readyState === WebSocket.OPEN) {
      ws.send(dataUrl);
    }
  } catch (e) {
    console.error("Capture error:", e);
  }
}

function stopStreaming() {
  isStreaming = false;
  clearReconnectTimer();
  if (captureInterval) {
    clearInterval(captureInterval);
    captureInterval = null;
  }
  targetTabId = null;
  if (ws) {
    const socketToClose = ws;
    ws = null;
    try {
      socketToClose.close();
    } catch (e) {
      console.error("WS close error:", e);
    }
  }
}

chrome.runtime.onMessage.addListener(async (msg) => {
  if (msg.action === "START") {
    const [currentTab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (currentTab && !isDashboardUrl(currentTab.url)) {
      targetTabId = currentTab.id;
    }
    isStreaming = true;
    connectWS();
    if (captureInterval) {
      clearInterval(captureInterval);
    }
    captureInterval = setInterval(captureAndSend, 1000); // Single 1 FPS capture loop
  }
  if (msg.action === "STOP") {
    stopStreaming();
  }
});

// ── One-shot capture (Objective 2 & 3) ─────────────────────
chrome.runtime.onMessageExternal.addListener(
  async (message, sender, sendResponse) => {
    if (message.action === "CAPTURE_ONCE") {
      try {
        const tabs = await chrome.tabs.query({ active: true });
        const tab = tabs.find((t) => t.url && !isDashboardUrl(t.url)) || tabs[0];
        if (!tab) {
          sendResponse({ error: "No active tab found" });
          return true;
        }
        const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, {
          format: "jpeg",
          quality: 85,
        });
        sendResponse({ image: dataUrl });
      } catch (e) {
        sendResponse({ error: e.message });
      }
    }
    return true;
  }
);
