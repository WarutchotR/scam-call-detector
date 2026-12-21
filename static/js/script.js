/**
 * Scam Call Detector — demo page.
 *
 * Talks to the FastAPI backend over /ws/analyze:
 *   server -> {status: "READY"}                       models loaded, waiting for play
 *   client -> {action: "start"}                       user pressed play
 *   server -> {type: "log", step, message}            pipeline progress
 *   server -> {type: "result", start, end, speaker, role, text, status, confidence, reason}
 *   server -> {type: "result", status: "WARNING", is_warning: true, reason}   Qwen warning
 *   server -> {status: "FINISHED"} | {status: "ERROR", text}
 * The backend sends each result when the audio reaches the end of that segment,
 * so results are shown as soon as they arrive.
 */

const $ = (id) => document.getElementById(id);

const audio = $('audio-source');
const playBtn = $('play-btn');
const restartBtn = $('restart-btn');
const seekBar = $('seek-bar');
const currentTimeEl = $('current-time');
const totalTimeEl = $('total-time');
const transcriptEl = $('transcription-box');
const connEl = $('connection-status');
const verdictEl = $('status-indicator');
const verdictBar = $('verdict-bar');
const verdictSub = $('verdict-sub');
const segmentsEl = $('segments-count');
const scamCountEl = $('scam-count');
const warningDialog = $('warning-dialog');

const state = {
    socket: null,
    ready: false,
    started: false,
    ended: false,
    finished: false,
    segments: 0,
    callerLines: 0,
    scams: 0,
    warned: false,
    callerSpeaker: null,
};

const ICONS = {
    playing: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 9h3v6H5zM10.5 5h3v14h-3zM16 8h3v8h-3z"/></svg>',
    done: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9.5 16.2 5.3 12l-1.4 1.4 5.6 5.6L20.1 8.4 18.7 7z"/></svg>',
};

const STATUS_LABEL = { SAFE: 'Looks safe', WAIT: 'Suspicious, listening', SCAM: 'Scam pattern' };

window.addEventListener('DOMContentLoaded', () => {
    setupPlayer();
    setupTextCheck();
    connect();
});

/* ---------------- Helpers ---------------- */

function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (c) => (
        { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
}

function formatTime(seconds) {
    if (!Number.isFinite(seconds)) return '0:00';
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
}

const pct = (x) => `${Math.round((Number(x) || 0) * 100)}%`;

/** Render the small subset of Markdown the SLM produces: **bold**, "- " and "1. " lists. */
function renderMarkdown(text) {
    const inline = (s) => escapeHtml(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    const out = [];
    let list = null;
    const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
    for (const raw of String(text || '').split(/\r?\n/)) {
        const line = raw.trim();
        let m;
        if (!line) { close(); continue; }
        if ((m = line.match(/^[-*•]\s+(.*)$/))) {
            if (list !== 'ul') { close(); out.push('<ul>'); list = 'ul'; }
            out.push(`<li>${inline(m[1])}</li>`);
        } else if ((m = line.match(/^\d+[.)]\s+(.*)$/))) {
            if (list !== 'ol') { close(); out.push('<ol>'); list = 'ol'; }
            out.push(`<li>${inline(m[1])}</li>`);
        } else {
            close();
            out.push(`<p>${inline(line)}</p>`);
        }
    }
    close();
    return out.join('');
}

/* ---------------- Connection ---------------- */

function setConn(kind, text) {
    connEl.className = `conn ${kind}`;
    connEl.querySelector('.status-text').textContent = text;
}

function connect() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    setConn('connecting', 'Connecting…');
    const socket = new WebSocket(`${protocol}//${location.host}/ws/analyze`);
    state.socket = socket;

    socket.onopen = () => setConn('processing', 'Loading models…');

    socket.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.status === 'READY') {
            state.ready = true;
            playBtn.disabled = false;
            setConn('connected', 'Ready');
            setVerdict('idle', 'Ready to play', 0, '');
            return;
        }
        if (data.status === 'FINISHED') {
            state.finished = true;
            setConn('connected', 'Analysis complete');
            refreshFinalVerdict();
            return;
        }
        if (data.status === 'ERROR') {
            setConn('error', 'Error');
            setVerdict('idle', 'Pipeline error', 0, data.text || '');
            return;
        }
        if (data.type === 'log') {
            logStage(data.step, data.message);
            return;
        }
        if (data.type === 'result' || data.text) {
            handleResult(data);
        }
    };

    socket.onerror = () => setConn('error', 'Connection error');
    socket.onclose = () => { if (!state.ready) setConn('error', 'Disconnected'); };
}

/* ---------------- Player ---------------- */

function setupPlayer() {
    const showDuration = () => { totalTimeEl.textContent = formatTime(audio.duration); };
    audio.addEventListener('loadedmetadata', showDuration);
    if (audio.readyState >= 1) showDuration();

    audio.addEventListener('timeupdate', () => {
        if (!audio.duration) return;
        seekBar.value = (audio.currentTime / audio.duration) * 100;
        currentTimeEl.textContent = formatTime(audio.currentTime);
    });

    audio.addEventListener('ended', () => {
        state.ended = true;
        playBtn.classList.remove('is-playing');
        playBtn.innerHTML = ICONS.done;
        playBtn.setAttribute('aria-label', 'Call finished');
        refreshFinalVerdict();
    });

    // One continuous run: the backend streams in step with the audio, so no pause or seek.
    playBtn.addEventListener('click', () => {
        if (!state.ready || state.started) return;
        state.started = true;
        if (state.socket && state.socket.readyState === WebSocket.OPEN) {
            state.socket.send(JSON.stringify({ action: 'start' }));
        }
        audio.play();
        playBtn.disabled = true;
        playBtn.classList.add('is-playing');
        playBtn.innerHTML = ICONS.playing;
        playBtn.setAttribute('aria-label', 'Playing');
        setConn('processing', 'Analyzing…');
        setVerdict('idle', 'Listening…', 0, '');
        const placeholder = transcriptEl.querySelector('.transcription-placeholder');
        if (placeholder) placeholder.textContent = 'Listening for the first sentence…';
    });

    restartBtn.addEventListener('click', () => location.reload());
}

/* ---------------- Pipeline stages ---------------- */

const STAGE_FOR_STEP = { PROCESS: 'asr', ASR: 'asr', CALLER: 'caller', BERT: 'scam', SCAM: 'scam', ALERT: 'scam', SLM: 'slm' };

function logStage(step, message) {
    const stage = STAGE_FOR_STEP[String(step || '').toUpperCase()];
    if (!stage) return;
    const item = document.querySelector(`.stages li[data-stage="${stage}"]`);
    if (!item) return;
    document.querySelectorAll('.stages li.active').forEach((li) => li.classList.remove('active'));
    item.classList.add('active', 'done');
    const log = item.querySelector('.stage-log');
    if (log) log.textContent = String(message || '').trim();
}

/* ---------------- Results ---------------- */

function handleResult(item) {
    const placeholder = transcriptEl.querySelector('.transcription-placeholder');
    if (placeholder) placeholder.remove();

    if (item.status === 'WARNING' && item.is_warning) {
        showWarning(item);
        return;
    }

    state.segments++;
    segmentsEl.textContent = state.segments;

    if (item.role === 'CALLER' && !state.callerSpeaker) {
        state.callerSpeaker = item.speaker;
        logStage('CALLER', `Caller is ${item.speaker}`);
    }

    appendLine(item);

    if (item.role === 'CALLER') {
        state.callerLines++;
        if (item.status === 'SCAM') {
            state.scams++;
            scamCountEl.textContent = state.scams;
        }
        if (!state.warned) {
            const kind = (item.status || 'SAFE').toLowerCase();
            setVerdict(kind, STATUS_LABEL[item.status] || item.status, item.confidence,
                `Last caller sentence: ${item.status} ${pct(item.confidence)}`);
        } else {
            verdictSub.textContent = `Last caller sentence: ${item.status} ${pct(item.confidence)}`;
        }
    }

    if (state.ended) refreshFinalVerdict();
}

function appendLine(item) {
    const isCaller = item.role === 'CALLER';
    const status = (item.status || '').toLowerCase();
    const li = document.createElement('li');
    li.className = `line ${isCaller ? 'caller' : 'receiver'}`;
    if (isCaller) li.dataset.status = status;

    const chip = isCaller && item.status
        ? `<span class="chip ${escapeHtml(status)}">${escapeHtml(item.status)} ${pct(item.confidence)}</span>`
        : '';
    li.innerHTML = `
        <div class="line-meta">
            <span>${isCaller ? 'Caller' : 'Receiver'}</span>
            <span>${formatTime(item.start)}</span>
            ${chip}
        </div>
        <p class="line-text">${escapeHtml(item.text)}</p>`;
    transcriptEl.appendChild(li);
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function showWarning(item) {
    state.warned = true;
    logStage('SLM', 'Warning delivered to the user.');
    setVerdict('alert', 'Scam call, warning issued', 1, `${state.scams} SCAM verdicts so far`);

    const li = document.createElement('li');
    li.className = 'line system';
    li.innerHTML = `
        <div class="line-meta"><span>Warning shown to the user</span><span>${formatTime(audio.currentTime)}</span></div>
        <p class="line-text">Three caller sentences were classified as SCAM. Qwen3-1.7B wrote a warning.</p>`;
    transcriptEl.appendChild(li);
    transcriptEl.scrollTop = transcriptEl.scrollHeight;

    $('warning-body').innerHTML = renderMarkdown(item.reason);
    if (typeof warningDialog.showModal === 'function') warningDialog.showModal();
}

/* ---------------- Verdict panel ---------------- */

function setVerdict(kind, text, confidence, sub) {
    verdictEl.dataset.state = kind;
    verdictEl.querySelector('.status-text').textContent = text;
    verdictBar.style.width = `${Math.max(0, Math.min(1, Number(confidence) || 0)) * 100}%`;
    verdictSub.textContent = sub || '';
}

function refreshFinalVerdict() {
    if (!state.ended && !state.finished) return;
    if (state.scams > 0) {
        setVerdict('alert', 'Scam call',
            1, `${state.scams} of ${state.callerLines} caller sentences classified SCAM`);
    } else if (state.callerLines > 0) {
        setVerdict('safe', 'No scam detected', 1, `${state.callerLines} caller sentences checked`);
    }
}

/* ---------------- Text check ---------------- */

function setupTextCheck() {
    const input = $('text-input');
    const button = $('check-text-btn');
    const result = $('text-result');
    if (!input || !button || !result) return;

    const run = async () => {
        const text = input.value.trim();
        if (!text) {
            result.innerHTML = '<p class="muted">Type or paste a message first.</p>';
            return;
        }
        button.disabled = true;
        button.textContent = 'Checking…';
        result.innerHTML = '<p class="muted">Scoring the message…</p>';
        try {
            const response = await fetch('/api/check-text', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text }),
            });
            const data = await response.json();
            if (data.error) throw new Error(data.error);
            const label = data.label || 'SAFE';
            const kind = label.toLowerCase();
            const headline = { SAFE: 'Looks safe', WAIT: 'Unclear, needs more context', SCAM: 'Likely a scam' }[label] || label;
            result.innerHTML = `
                <div class="result-row">
                    <span class="chip ${escapeHtml(kind)}">${escapeHtml(label)} ${pct(data.confidence)}</span>
                    <strong>${escapeHtml(headline)}</strong>
                </div>
                <div class="meter"><span style="width:${Math.round((data.confidence || 0) * 100)}%;background:var(--${escapeHtml(kind)})"></span></div>
                ${data.reason ? `<div class="result-reason">${renderMarkdown(data.reason)}</div>` : ''}`;
        } catch (error) {
            result.innerHTML = `<p class="muted">Could not check the message: ${escapeHtml(error.message)}</p>`;
        } finally {
            button.disabled = false;
            button.textContent = 'Check message';
        }
    };

    button.addEventListener('click', run);
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
    });
}
