const THEME_KEY = 'bizzguide_theme';

const MOON_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';
const SUN_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>';
const PENCIL_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg>';
const TRASH_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/></svg>';

export function initTheme(themeBtn) {
    function applyTheme(theme) {
        document.documentElement.setAttribute('data-theme', theme);
        localStorage.setItem(THEME_KEY, theme);
        themeBtn.innerHTML = theme === 'dark' ? `${MOON_SVG}<span>Dark</span>` : `${SUN_SVG}<span>Light</span>`;
    }

    const savedTheme = localStorage.getItem(THEME_KEY)
        || (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
    applyTheme(savedTheme);

    themeBtn.addEventListener('click', () => {
        const cur = document.documentElement.getAttribute('data-theme');
        applyTheme(cur === 'dark' ? 'light' : 'dark');
    });
}

export function initSidebarToggle({ sidebar, mobileBackdrop, openBtn, closeBtn }) {
    function toggleSidebar() {
        if (window.innerWidth <= 768) {
            const open = sidebar.classList.toggle('mobile-open');
            mobileBackdrop.classList.toggle('visible', open);
        } else {
            sidebar.classList.toggle('collapsed');
        }
    }

    function closeMobileSidebar() {
        if (window.innerWidth <= 768) {
            sidebar.classList.remove('mobile-open');
            mobileBackdrop.classList.remove('visible');
        }
    }

    openBtn.addEventListener('click', toggleSidebar);
    closeBtn.addEventListener('click', toggleSidebar);
    mobileBackdrop.addEventListener('click', () => {
        sidebar.classList.remove('mobile-open');
        mobileBackdrop.classList.remove('visible');
    });

    return { closeMobileSidebar };
}

function getDateBucket(isoStr) {
    const dt = new Date(isoStr);
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const startOfTarget = new Date(dt.getFullYear(), dt.getMonth(), dt.getDate());
    const diffDays = Math.round((startOfToday - startOfTarget) / 86400000);
    if (diffDays <= 0) return 'Today';
    if (diffDays === 1) return 'Yesterday';
    if (diffDays <= 7) return 'Previous 7 Days';
    return 'Older';
}

export function renderConversationList({
    convList,
    items,
    activeSessionId,
    searchQuery = '',
    onSelect,
    onRename,
    onDelete
}) {
    convList.innerHTML = '';
    const q = searchQuery.trim().toLowerCase();
    const filtered = q
        ? items.filter(i => (i.title || 'New Conversation').toLowerCase().includes(q))
        : items;

    if (!filtered.length) {
        const empty = document.createElement('div');
        empty.className = 'conv-group-label';
        empty.textContent = q ? 'No matching conversations' : 'No conversations yet';
        convList.appendChild(empty);
        return;
    }

    const buckets = {
        'Today': [],
        'Yesterday': [],
        'Previous 7 Days': [],
        'Older': []
    };
    filtered.forEach(item => {
        buckets[getDateBucket(item.updated_at)].push(item);
    });

    function startInlineRename(row, titleSpan, item) {
        const input = document.createElement('input');
        input.type = 'text';
        input.className = 'conv-rename-input';
        input.value = item.title || 'New Conversation';
        titleSpan.replaceWith(input);
        input.focus();
        input.select();

        let finished = false;
        async function commit() {
            if (finished) return;
            finished = true;
            const nextTitle = input.value.trim();
            if (nextTitle && nextTitle !== (item.title || '')) {
                const ok = await onRename(item, nextTitle);
                if (!ok && input.isConnected) {
                    input.replaceWith(titleSpan);
                }
            } else {
                input.replaceWith(titleSpan);
            }
        }

        input.addEventListener('click', e => e.stopPropagation());
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                commit();
            } else if (e.key === 'Escape') {
                finished = true;
                input.replaceWith(titleSpan);
            }
        });
        input.addEventListener('blur', commit);
    }

    Object.entries(buckets).forEach(([label, list]) => {
        if (!list.length) return;
        const lbl = document.createElement('div');
        lbl.className = 'conv-group-label';
        lbl.textContent = label;
        convList.appendChild(lbl);

        list.forEach(item => {
            const row = document.createElement('div');
            row.className = 'conv-item' + (item.session_id === activeSessionId ? ' active' : '');

            const titleSpan = document.createElement('span');
            titleSpan.className = 'conv-title';
            titleSpan.textContent = item.title || 'New Conversation';
            titleSpan.title = item.title || 'New Conversation';
            row.appendChild(titleSpan);

            const actions = document.createElement('div');
            actions.className = 'conv-actions';

            const renameBtn = document.createElement('button');
            renameBtn.type = 'button';
            renameBtn.className = 'icon-btn';
            renameBtn.innerHTML = PENCIL_SVG;
            renameBtn.title = 'Rename';
            renameBtn.setAttribute('aria-label', 'Rename conversation');
            renameBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                startInlineRename(row, titleSpan, item);
            });

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'icon-btn danger';
            delBtn.innerHTML = TRASH_SVG;
            delBtn.title = 'Delete';
            delBtn.setAttribute('aria-label', 'Delete conversation');
            delBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                onDelete(item);
            });

            actions.appendChild(renameBtn);
            actions.appendChild(delBtn);
            row.appendChild(actions);

            row.addEventListener('click', () => onSelect(item.session_id));
            convList.appendChild(row);
        });
    });
}
