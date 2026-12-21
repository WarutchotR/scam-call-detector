/**
 * Replay shim for the static (GitHub Pages) demo.
 *
 * The live app streams results from FastAPI over a WebSocket (/ws/analyze).
 * On a static host there is no backend, so this file swaps window.WebSocket
 * for a small stand-in that replays recorded messages from
 * replay/scam_bank.json, timed against the <audio> element. The demo UI
 * (static/js/script.js) runs unchanged on top of it.
 *
 * JSON format: { "messages": [ { "at": <seconds after start>, ...message } ] },
 * where each message is exactly what the backend sent over the socket in a
 * recorded run, and "at" is when it arrived.
 * Load this script BEFORE static/js/script.js.
 */
(function () {
    const DATA_URL = 'replay/scam_bank.json';

    class ReplaySocket {
        static CONNECTING = 0;
        static OPEN = 1;
        static CLOSING = 2;
        static CLOSED = 3;

        constructor() {
            this.readyState = ReplaySocket.CONNECTING;
            this.onopen = this.onmessage = this.onerror = this.onclose = null;
            this._queue = [];
            this._timer = null;

            fetch(DATA_URL)
                .then((r) => {
                    if (!r.ok) throw new Error(`HTTP ${r.status}`);
                    return r.json();
                })
                .then((data) => {
                    this._queue = data.messages.slice().sort((a, b) => a.at - b.at);
                    this.readyState = ReplaySocket.OPEN;
                    this.onopen && this.onopen({});
                    this._emit({ status: 'READY', message: 'Replay data loaded. Waiting for play...' });
                })
                .catch((err) => {
                    console.error('Replay data failed to load:', err);
                    this.readyState = ReplaySocket.CLOSED;
                    this.onerror && this.onerror(err);
                    this.onclose && this.onclose({});
                });
        }

        send(raw) {
            let msg;
            try { msg = JSON.parse(raw); } catch (e) { return; }
            if (msg.action !== 'start' || this._timer) return;

            const audio = document.getElementById('audio-source');
            let endedAt = null;
            audio.addEventListener('ended', () => { endedAt = performance.now(); });
            const tick = () => {
                // Follow the audio clock; after the audio ends, keep counting in
                // real seconds so late results arrive as late as they did in the run.
                const now = endedAt === null
                    ? audio.currentTime
                    : audio.duration + (performance.now() - endedAt) / 1000;
                while (this._queue.length && this._queue[0].at <= now) {
                    const { at, ...payload } = this._queue.shift();
                    this._emit(payload);
                }
                if (!this._queue.length) {
                    this._flush();
                }
            };
            this._timer = setInterval(tick, 100);
        }

        close() {
            clearInterval(this._timer);
            this.readyState = ReplaySocket.CLOSED;
        }

        _flush() {
            clearInterval(this._timer);
            if (this._finished) return;
            this._finished = true;
            this._queue.forEach(({ at, ...payload }) => this._emit(payload));
            this._queue = [];
            this._emit({ status: 'FINISHED' });
        }

        _emit(obj) {
            this.onmessage && this.onmessage({ data: JSON.stringify(obj) });
        }
    }

    window.WebSocket = ReplaySocket;
})();
