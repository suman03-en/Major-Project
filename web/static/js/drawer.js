export function createDrawerController({
    drawer,
    drawerBody,
    tabCitations,
    tabProcedure,
    closeBtn,
    toggleBtn
}) {
    let activeTab = 'citations';
    let currentCitations = [];
    let selectedCiteIdx = 0;
    let currentNavigation = null;
    let currentActiveProcess = '';

    function syncTabs() {
        const isCite = activeTab === 'citations';
        tabCitations.classList.toggle('active', isCite);
        tabCitations.setAttribute('aria-selected', String(isCite));
        tabProcedure.classList.toggle('active', !isCite);
        tabProcedure.setAttribute('aria-selected', String(!isCite));
    }

    function open(tab = activeTab) {
        activeTab = tab;
        drawer.hidden = false;
        toggleBtn?.classList.add('active');
        syncTabs();
        render();
    }

    function close() {
        drawer.hidden = true;
        toggleBtn?.classList.remove('active');
    }

    function toggle() {
        if (drawer.hidden) open(activeTab);
        else close();
    }

    function setCitations(citations = [], idx = 0) {
        currentCitations = Array.isArray(citations) ? citations : [];
        selectedCiteIdx = Math.max(0, Math.min(idx, Math.max(0, currentCitations.length - 1)));
        if (!drawer.hidden && activeTab === 'citations') render();
    }

    function openCitations(citations = [], idx = 0) {
        setCitations(citations, idx);
        open('citations');
    }

    function setProcedure(navigation = null, activeProcess = '') {
        currentNavigation = navigation || null;
        currentActiveProcess = activeProcess || (navigation?.process_name || '');
        if (!drawer.hidden && activeTab === 'procedure') render();
    }

    function openProcedure() {
        open('procedure');
    }

    function reset() {
        currentCitations = [];
        selectedCiteIdx = 0;
        currentNavigation = null;
        currentActiveProcess = '';
        if (!drawer.hidden) render();
    }

    function renderCitationsView() {
        if (!currentCitations.length) {
            const empty = document.createElement('div');
            empty.className = 'drawer-empty';
            empty.textContent = 'Click any Citation chip below an answer to inspect the grounded Provision.';
            drawerBody.appendChild(empty);
            return;
        }

        const cite = currentCitations[selectedCiteIdx];
        const status = (cite.status || 'active').toLowerCase();

        const navBar = document.createElement('div');
        navBar.className = 'drawer-nav-bar';
        const counter = document.createElement('span');
        counter.textContent = `Citation ${selectedCiteIdx + 1} of ${currentCitations.length}`;
        const navBtns = document.createElement('div');
        navBtns.className = 'drawer-nav-btns';

        const prevBtn = document.createElement('button');
        prevBtn.type = 'button';
        prevBtn.className = 'action-pill';
        prevBtn.textContent = '← Prev';
        prevBtn.disabled = selectedCiteIdx === 0;
        prevBtn.addEventListener('click', () => {
            if (selectedCiteIdx > 0) {
                selectedCiteIdx -= 1;
                render();
            }
        });

        const nextBtn = document.createElement('button');
        nextBtn.type = 'button';
        nextBtn.className = 'action-pill';
        nextBtn.textContent = 'Next →';
        nextBtn.disabled = selectedCiteIdx >= currentCitations.length - 1;
        nextBtn.addEventListener('click', () => {
            if (selectedCiteIdx < currentCitations.length - 1) {
                selectedCiteIdx += 1;
                render();
            }
        });

        navBtns.appendChild(prevBtn);
        navBtns.appendChild(nextBtn);
        navBar.appendChild(counter);
        navBar.appendChild(navBtns);
        drawerBody.appendChild(navBar);

        const card = document.createElement('div');
        card.className = 'drawer-card';

        const title = document.createElement('h3');
        title.className = 'drawer-card-title';
        title.textContent = cite.label || cite.act_source || 'Statutory Provision';

        const metaRow = document.createElement('div');
        metaRow.className = 'drawer-meta-row';
        const actSpan = document.createElement('span');
        actSpan.textContent = cite.act_source || 'Nepal Act';
        const badge = document.createElement('span');
        badge.className = `status-badge ${status}`;
        badge.textContent = status;
        metaRow.appendChild(actSpan);
        metaRow.appendChild(badge);

        const excerpt = document.createElement('div');
        excerpt.className = 'drawer-excerpt';
        excerpt.textContent = cite.excerpt || 'No Provision excerpt available.';

        card.appendChild(title);
        card.appendChild(metaRow);
        card.appendChild(excerpt);
        drawerBody.appendChild(card);

        if (currentCitations.length > 1) {
            const list = document.createElement('div');
            list.className = 'drawer-cite-list';
            currentCitations.forEach((item, i) => {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'drawer-cite-item' + (i === selectedCiteIdx ? ' active' : '');
                const lbl = document.createElement('span');
                lbl.textContent = `[${i + 1}] ${item.label || item.act_source || 'Provision'}`;
                const st = document.createElement('span');
                st.className = `cite-status-dot ${(item.status || 'active').toLowerCase()}`;
                btn.appendChild(lbl);
                btn.appendChild(st);
                btn.addEventListener('click', () => {
                    selectedCiteIdx = i;
                    render();
                });
                list.appendChild(btn);
            });
            drawerBody.appendChild(list);
        }
    }

    function renderProcedureView() {
        if (!currentNavigation && !currentActiveProcess) {
            const empty = document.createElement('div');
            empty.className = 'drawer-empty';
            empty.textContent = 'No active Procedure in this Conversation yet.';
            drawerBody.appendChild(empty);
            return;
        }

        const card = document.createElement('div');
        card.className = 'drawer-card';

        const title = document.createElement('h3');
        title.className = 'drawer-card-title';
        title.textContent = currentNavigation?.process_name || currentActiveProcess;
        card.appendChild(title);

        if (!currentNavigation) {
            const note = document.createElement('p');
            note.style.margin = '0.25rem 0 0';
            note.style.fontSize = '0.84rem';
            note.style.color = 'var(--text-muted)';
            note.textContent = 'Active Procedure tracked in this Conversation. Ask for the next step or details to load step-by-step progress.';
            card.appendChild(note);
            drawerBody.appendChild(card);
            return;
        }

        const metaRow = document.createElement('div');
        metaRow.className = 'drawer-meta-row';
        const stepCount = document.createElement('span');
        stepCount.textContent = `Step ${currentNavigation.current_step} of ${currentNavigation.total_steps}`;
        const pct = document.createElement('span');
        pct.className = 'status-badge';
        pct.textContent = currentNavigation.is_complete ? 'Completed' : `${Math.round(currentNavigation.progress_pct || 0)}%`;
        metaRow.appendChild(stepCount);
        metaRow.appendChild(pct);
        card.appendChild(metaRow);

        const track = document.createElement('div');
        track.className = 'procedure-progress-track';
        const fill = document.createElement('div');
        fill.className = 'procedure-progress-fill';
        fill.style.width = `${Math.max(0, Math.min(100, currentNavigation.progress_pct || 0))}%`;
        track.appendChild(fill);
        card.appendChild(track);

        const step = currentNavigation.step || {};
        if (step.name || step.title) {
            const stepTitle = document.createElement('div');
            stepTitle.className = 'procedure-step-name';
            stepTitle.textContent = step.name || step.title;
            card.appendChild(stepTitle);
        }

        const grid = document.createElement('div');
        grid.className = 'procedure-meta-grid';
        const fields = [
            ['Office', step.office || step.authority],
            ['Timeline', step.timeline || step.wait_time || step.duration],
            ['Fee', step.fee || step.fees]
        ];
        fields.forEach(([label, val]) => {
            if (!val) return;
            const cell = document.createElement('div');
            cell.className = 'procedure-meta-cell';
            const lbl = document.createElement('span');
            lbl.className = 'procedure-meta-label';
            lbl.textContent = label;
            const value = document.createElement('span');
            value.textContent = String(val);
            cell.appendChild(lbl);
            cell.appendChild(value);
            grid.appendChild(cell);
        });
        if (grid.children.length) card.appendChild(grid);

        const docs = Array.isArray(step.documents) ? step.documents : (Array.isArray(step.required_documents) ? step.required_documents : []);
        if (docs.length) {
            const docWrap = document.createElement('div');
            docWrap.style.marginTop = '0.7rem';
            const lbl = document.createElement('span');
            lbl.className = 'procedure-meta-label';
            lbl.textContent = 'Required Documents';
            const ul = document.createElement('ul');
            ul.className = 'drawer-doc-list';
            docs.forEach(d => {
                const li = document.createElement('li');
                li.textContent = typeof d === 'string' ? d : (d.name || JSON.stringify(d));
                ul.appendChild(li);
            });
            docWrap.appendChild(lbl);
            docWrap.appendChild(ul);
            card.appendChild(docWrap);
        }

        drawerBody.appendChild(card);
    }

    function render() {
        drawerBody.innerHTML = '';
        if (activeTab === 'citations') renderCitationsView();
        else renderProcedureView();
    }

    tabCitations.addEventListener('click', () => open('citations'));
    tabProcedure.addEventListener('click', () => open('procedure'));
    closeBtn.addEventListener('click', close);
    toggleBtn?.addEventListener('click', toggle);

    return {
        open,
        close,
        toggle,
        setCitations,
        openCitations,
        setProcedure,
        openProcedure,
        reset
    };
}
