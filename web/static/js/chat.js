import { streamQuery } from './api.js';
import { renderSafeMarkdown } from './markdown.js';

export const STARTER_GROUPS = [
    {
        title: 'Procedures · प्रक्रिया र दर्ता',
        items: [
            { text: 'कम्पनी दर्ता कसरी गर्ने?', sub: 'Step-by-step registration Procedure' },
            { text: 'What documents are needed to register a private company?', sub: 'Checklist, office & fees' }
        ]
    },
    {
        title: 'Acts & Sections · ऐन र दफा',
        items: [
            { text: 'दफा ४३ मा के व्यवस्था छ?', sub: 'Statutory Provision lookup' },
            { text: 'How to register a non-profit company in Nepal?', sub: 'Section 166 requirements' }
        ]
    }
];

const SCALE_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/></svg>';
const CHEVRON_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>';
const ARROW_UP_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';
const STOP_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/></svg>';
const COPY_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>';
const REGEN_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>';

const INTENT_LABELS = {
    procedural: 'Procedure',
    legal_fact: 'Statutory Fact',
    out_of_scope: 'Out of Scope'
};

export function createChatController({
    chatScroll,
    chatColumn,
    queryInput,
    sendBtn,
    welcomeTemplate,
    drawer,
    getSessionId,
    ensureSessionId,
    setSessionId,
    getMessages,
    onFinalLoaded
}) {
    let activeAbortController = null;
    let isStreaming = false;

    function autoResizeInput() {
        queryInput.style.height = 'auto';
        queryInput.style.height = Math.min(queryInput.scrollHeight, 180) + 'px';
    }

    function setStreamingState(streaming) {
        isStreaming = streaming;
        queryInput.disabled = streaming;
        if (streaming) {
            sendBtn.innerHTML = STOP_SVG;
            sendBtn.classList.add('stop');
            sendBtn.title = 'Stop generating';
            sendBtn.setAttribute('aria-label', 'Stop generating');
        } else {
            sendBtn.innerHTML = ARROW_UP_SVG;
            sendBtn.classList.remove('stop');
            sendBtn.title = 'Send';
            sendBtn.setAttribute('aria-label', 'Send message');
        }
    }

    function appendUserRow(text) {
        const welcome = chatColumn.querySelector('.welcome-state');
        if (welcome) welcome.remove();
        const row = document.createElement('div');
        row.className = 'msg-row user';
        const bubble = document.createElement('div');
        bubble.className = 'user-bubble';
        bubble.textContent = text;
        row.appendChild(bubble);
        chatColumn.appendChild(row);
        chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function addThinkingStep(row, message, active = true) {
        const list = row.querySelector('.thinking-steps');
        const prev = list.querySelector('.thinking-step.active');
        if (prev) {
            prev.classList.remove('active');
            const icon = prev.querySelector('.step-icon');
            if (icon) icon.outerHTML = '<span class="step-icon">✓</span>';
        }
        const li = document.createElement('li');
        li.className = 'thinking-step' + (active ? ' active' : '');
        li.innerHTML = active
            ? '<span class="step-icon step-spinner"></span><span></span>'
            : '<span class="step-icon">✓</span><span></span>';
        li.querySelector('span:last-child').textContent = message;
        list.appendChild(li);
        chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function createAssistantRow(initialSteps = [], streaming = true) {
        const welcome = chatColumn.querySelector('.welcome-state');
        if (welcome) welcome.remove();
        const row = document.createElement('div');
        row.className = 'msg-row assistant';
        row.innerHTML = `
            <div class="assistant-avatar" aria-hidden="true">${SCALE_SVG}</div>
            <div class="assistant-body">
                <div class="turn-meta" hidden></div>
                <details class="thinking-box" ${streaming ? 'open' : ''}>
                    <summary>
                        <span class="step-spinner"></span>
                        <span class="thinking-title">सोच्दैछु… (Retrieving)</span>
                    </summary>
                    <ul class="thinking-steps"></ul>
                </details>
                <div class="answer-markdown"></div>
                <div class="procedure-container"></div>
                <div class="sources-container"></div>
                <div class="msg-actions" hidden></div>
            </div>
        `;
        initialSteps.forEach(s => addThinkingStep(row, s, false));
        chatColumn.appendChild(row);
        chatScroll.scrollTop = chatScroll.scrollHeight;
        return row;
    }

    function finalizeThinking(row) {
        const details = row.querySelector('.thinking-box');
        if (!details) return;
        const list = details.querySelector('.thinking-steps');
        const prev = list.querySelector('.thinking-step.active');
        if (prev) {
            prev.classList.remove('active');
            const icon = prev.querySelector('.step-icon');
            if (icon) icon.outerHTML = '<span class="step-icon">✓</span>';
        }
        if (list.children.length === 0) {
            details.remove();
            return;
        }
        const summary = details.querySelector('summary');
        summary.innerHTML = `<span class="thinking-chevron">${CHEVRON_SVG}</span><span>प्रक्रिया (${list.children.length} steps)</span>`;
        details.open = false;
    }

    function renderTurnMeta(row, intent) {
        if (!intent || !INTENT_LABELS[intent]) return;
        const meta = row.querySelector('.turn-meta');
        meta.innerHTML = '';
        const badge = document.createElement('span');
        badge.className = `intent-badge ${intent}`;
        badge.textContent = INTENT_LABELS[intent];
        meta.appendChild(badge);
        meta.hidden = false;
    }

    function renderProcedureCard(row, navigation) {
        const container = row.querySelector('.procedure-container');
        container.innerHTML = '';
        if (!navigation) return;

        const card = document.createElement('div');
        card.className = 'procedure-card';

        const header = document.createElement('div');
        header.className = 'procedure-card-header';
        const title = document.createElement('div');
        title.className = 'procedure-card-title';
        title.textContent = navigation.process_name || 'Procedure';
        const badge = document.createElement('span');
        badge.className = 'procedure-step-badge';
        badge.textContent = navigation.is_complete
            ? 'Completed'
            : `Step ${navigation.current_step} of ${navigation.total_steps}`;
        header.appendChild(title);
        header.appendChild(badge);
        card.appendChild(header);

        const track = document.createElement('div');
        track.className = 'procedure-progress-track';
        const fill = document.createElement('div');
        fill.className = 'procedure-progress-fill';
        fill.style.width = `${Math.max(0, Math.min(100, navigation.progress_pct || 0))}%`;
        track.appendChild(fill);
        card.appendChild(track);

        const step = navigation.step || {};
        if (step.name || step.title) {
            const stepName = document.createElement('div');
            stepName.className = 'procedure-step-name';
            stepName.textContent = step.name || step.title;
            card.appendChild(stepName);
        }

        const grid = document.createElement('div');
        grid.className = 'procedure-meta-grid';
        const docs = Array.isArray(step.documents) ? step.documents : (Array.isArray(step.required_documents) ? step.required_documents : []);
        const cells = [
            ['Office', step.office || step.authority],
            ['Timeline', step.timeline || step.wait_time || step.duration],
            ['Fee', step.fee || step.fees],
            ['Documents', docs.length ? `${docs.length} required` : '']
        ];
        cells.forEach(([lblText, val]) => {
            if (!val) return;
            const cell = document.createElement('div');
            cell.className = 'procedure-meta-cell';
            const lbl = document.createElement('span');
            lbl.className = 'procedure-meta-label';
            lbl.textContent = lblText;
            const value = document.createElement('span');
            value.textContent = String(val);
            cell.appendChild(lbl);
            cell.appendChild(value);
            grid.appendChild(cell);
        });
        if (grid.children.length) card.appendChild(grid);

        const footer = document.createElement('div');
        footer.className = 'procedure-card-footer';
        const inspectBtn = document.createElement('button');
        inspectBtn.type = 'button';
        inspectBtn.className = 'action-pill';
        inspectBtn.textContent = 'Inspect Procedure →';
        inspectBtn.addEventListener('click', () => {
            drawer.setProcedure(navigation);
            drawer.openProcedure();
        });
        footer.appendChild(inspectBtn);
        card.appendChild(footer);

        container.appendChild(card);
    }

    function renderSources(row, citations) {
        const container = row.querySelector('.sources-container');
        container.innerHTML = '';
        if (!citations || !citations.length) return;

        const strip = document.createElement('div');
        strip.className = 'citations-strip';

        const label = document.createElement('div');
        label.className = 'citations-strip-label';
        label.textContent = `Citations (${citations.length})`;
        strip.appendChild(label);

        const pills = document.createElement('div');
        pills.className = 'source-pills';

        citations.forEach((cite, idx) => {
            const pill = document.createElement('button');
            pill.type = 'button';
            pill.className = 'source-pill';

            const idxSpan = document.createElement('span');
            idxSpan.className = 'cite-index';
            idxSpan.textContent = `[${idx + 1}]`;

            const textSpan = document.createElement('span');
            textSpan.textContent = cite.label || cite.act_source || 'Provision';

            const dot = document.createElement('span');
            dot.className = `cite-status-dot ${(cite.status || 'active').toLowerCase()}`;
            dot.title = `Status: ${cite.status || 'active'}`;

            pill.appendChild(idxSpan);
            pill.appendChild(textSpan);
            pill.appendChild(dot);

            pill.addEventListener('click', () => {
                chatColumn.querySelectorAll('.source-pill.active').forEach(p => p.classList.remove('active'));
                pill.classList.add('active');
                drawer.openCitations(citations, idx);
            });
            pills.appendChild(pill);
        });

        strip.appendChild(pills);
        container.appendChild(strip);
    }

    function finalizeAssistantRow(row, data, isLatest = true) {
        finalizeThinking(row);
        renderTurnMeta(row, data.intent);

        const mdEl = row.querySelector('.answer-markdown');
        mdEl.innerHTML = renderSafeMarkdown(data.answer || '');

        renderProcedureCard(row, data.navigation || null);
        if (data.navigation) {
            drawer.setProcedure(data.navigation);
        }

        const citations = Array.isArray(data.citations)
            ? data.citations
            : (data.chunks || []).map(c => ({
                label: `${c.act_source || ''}${c.hierarchy?.sec ? ', दफा ' + c.hierarchy.sec : ''}`,
                act_source: c.act_source || '',
                excerpt: (c.text || '').slice(0, 400),
                status: c.status || 'active'
            }));
        renderSources(row, citations);
        if (isLatest && citations.length) {
            drawer.setCitations(citations, 0);
        }

        const actions = row.querySelector('.msg-actions');
        actions.innerHTML = '';
        actions.hidden = false;

        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'action-pill';
        copyBtn.innerHTML = `${COPY_SVG}<span>Copy</span>`;
        copyBtn.addEventListener('click', async () => {
            try {
                await navigator.clipboard.writeText(data.answer || '');
                copyBtn.innerHTML = '<span>✓ Copied</span>';
                setTimeout(() => (copyBtn.innerHTML = `${COPY_SVG}<span>Copy</span>`), 1500);
            } catch (_) {}
        });
        actions.appendChild(copyBtn);

        if (isLatest) {
            const regenBtn = document.createElement('button');
            regenBtn.type = 'button';
            regenBtn.className = 'action-pill';
            regenBtn.innerHTML = `${REGEN_SVG}<span>Regenerate</span>`;
            regenBtn.addEventListener('click', () => regenerateLast());
            actions.appendChild(regenBtn);
        }

        chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function renderThread() {
        chatColumn.innerHTML = '';
        const messages = getMessages();
        if (!messages.length) {
            const frag = welcomeTemplate.content.cloneNode(true);
            const sectionsEl = frag.querySelector('.starter-sections');
            STARTER_GROUPS.forEach(group => {
                const groupEl = document.createElement('div');
                groupEl.className = 'starter-group';
                const titleEl = document.createElement('div');
                titleEl.className = 'starter-group-title';
                titleEl.textContent = group.title;
                groupEl.appendChild(titleEl);

                group.items.forEach(s => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 'starter-chip';
                    btn.innerHTML = '<strong></strong><span></span>';
                    btn.querySelector('strong').textContent = s.text;
                    btn.querySelector('span').textContent = s.sub;
                    btn.addEventListener('click', () => {
                        queryInput.value = s.text;
                        autoResizeInput();
                        sendQuery();
                    });
                    groupEl.appendChild(btn);
                });
                sectionsEl.appendChild(groupEl);
            });
            chatColumn.appendChild(frag);
            return;
        }

        messages.forEach((msg, idx) => {
            if (msg.role === 'user') {
                appendUserRow(msg.content);
            } else {
                const isLast = idx === messages.length - 1;
                const row = createAssistantRow(msg.steps || [], false);
                finalizeAssistantRow(row, {
                    answer: msg.content,
                    citations: msg.citations || [],
                    chunks: []
                }, isLast);
            }
        });
        chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    async function runStreamRequest(query, regenerate = false, targetRow = null) {
        const sessionId = ensureSessionId();
        activeAbortController = new AbortController();
        setStreamingState(true);

        const botRow = targetRow || createAssistantRow([], true);
        let streamedText = '';

        try {
            await streamQuery({
                query,
                sessionId,
                regenerate,
                signal: activeAbortController.signal,
                onStep: (payload) => addThinkingStep(botRow, payload.message, true),
                onToken: (payload) => {
                    streamedText += payload.text || '';
                    botRow.querySelector('.answer-markdown').innerHTML = renderSafeMarkdown(streamedText);
                    chatScroll.scrollTop = chatScroll.scrollHeight;
                },
                onFinal: async (payload) => {
                    if (payload.session_id) setSessionId(payload.session_id);
                    finalizeAssistantRow(botRow, payload, true);
                    await onFinalLoaded(getSessionId(), payload);
                }
            });
        } catch (err) {
            finalizeThinking(botRow);
            if (err.name === 'AbortError') {
                if (!streamedText) {
                    botRow.querySelector('.answer-markdown').textContent = 'Generation stopped.';
                }
            } else {
                botRow.querySelector('.answer-markdown').textContent = `त्रुटि (Error): ${err.message}`;
            }
        } finally {
            activeAbortController = null;
            setStreamingState(false);
            queryInput.focus();
        }
    }

    function sendQuery() {
        if (isStreaming && activeAbortController) {
            activeAbortController.abort();
            return;
        }
        const query = queryInput.value.trim();
        if (!query) return;

        queryInput.value = '';
        autoResizeInput();
        chatColumn.querySelectorAll('.action-pill').forEach(b => {
            if (b.textContent.includes('Regenerate')) b.remove();
        });
        appendUserRow(query);
        runStreamRequest(query, false, null);
    }

    function regenerateLast() {
        if (isStreaming) return;
        const lastUser = [...getMessages()].reverse().find(m => m.role === 'user');
        if (!lastUser) return;
        const rows = chatColumn.querySelectorAll('.msg-row.assistant');
        const lastRow = rows[rows.length - 1];
        if (lastRow) lastRow.remove();
        runStreamRequest(lastUser.content, true, null);
    }

    function abortIfStreaming() {
        if (isStreaming && activeAbortController) activeAbortController.abort();
    }

    return {
        autoResizeInput,
        renderThread,
        sendQuery,
        abortIfStreaming,
        getIsStreaming: () => isStreaming
    };
}
