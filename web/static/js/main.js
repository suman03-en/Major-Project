import {
    deleteConversation,
    fetchConversation,
    fetchConversations,
    renameConversation
} from './api.js';
import { createChatController } from './chat.js';
import { createDrawerController } from './drawer.js';
import {
    initSidebarToggle,
    initTheme,
    renderConversationList
} from './sidebar.js';

const ACTIVE_KEY = 'bizzguide_active_session_id';

const sidebar = document.getElementById('sidebar');
const mobileBackdrop = document.getElementById('mobileBackdrop');
const convList = document.getElementById('convList');
const convSearchInput = document.getElementById('convSearchInput');
const chatScroll = document.getElementById('chatScroll');
const chatColumn = document.getElementById('chatColumn');
const topbarTitle = document.getElementById('topbarTitle');
const activeProcessBadge = document.getElementById('activeProcessBadge');
const activeProcessName = document.getElementById('activeProcessName');
const queryInput = document.getElementById('queryInput');
const sendBtn = document.getElementById('sendBtn');
const themeBtn = document.getElementById('themeBtn');
const welcomeTemplate = document.getElementById('welcomeTemplate');
const confirmDialog = document.getElementById('confirmDialog');
const confirmMessage = document.getElementById('confirmMessage');
const confirmCancelBtn = document.getElementById('confirmCancelBtn');
const confirmOkBtn = document.getElementById('confirmOkBtn');
const toastRegion = document.getElementById('toastRegion');

let activeSessionId = localStorage.getItem(ACTIVE_KEY) || '';
let activeMessages = [];
let cachedConversations = [];
let lastNavigation = null;

function showToast(text) {
    const el = document.createElement('div');
    el.className = 'toast-item';
    el.textContent = text;
    toastRegion.appendChild(el);
    setTimeout(() => el.remove(), 2600);
}

function askDeleteConfirmation(title) {
    return new Promise((resolve) => {
        confirmMessage.textContent = `Delete "${title || 'New Conversation'}"? This cannot be undone.`;
        confirmDialog.showModal();

        const cleanup = (result) => {
            confirmOkBtn.removeEventListener('click', onOk);
            confirmCancelBtn.removeEventListener('click', onCancel);
            confirmDialog.removeEventListener('cancel', onCancel);
            if (confirmDialog.open) confirmDialog.close();
            resolve(result);
        };
        const onOk = () => cleanup(true);
        const onCancel = () => cleanup(false);

        confirmOkBtn.addEventListener('click', onOk);
        confirmCancelBtn.addEventListener('click', onCancel);
        confirmDialog.addEventListener('cancel', onCancel);
    });
}

function setSessionId(id) {
    activeSessionId = id;
    localStorage.setItem(ACTIVE_KEY, activeSessionId);
}

function ensureSessionId() {
    if (!activeSessionId) {
        const next = (crypto.randomUUID && crypto.randomUUID()) || String(Date.now());
        setSessionId(next);
    }
    return activeSessionId;
}

function updateActiveProcessUI(processName, navigation = null) {
    if (navigation) lastNavigation = navigation;
    const name = navigation?.process_name || processName || '';
    if (name) {
        activeProcessName.textContent = name;
        activeProcessBadge.hidden = false;
        drawer.setProcedure(navigation || lastNavigation, name);
    } else {
        activeProcessBadge.hidden = true;
        activeProcessName.textContent = '';
    }
}

initTheme(themeBtn);
const { closeMobileSidebar } = initSidebarToggle({
    sidebar,
    mobileBackdrop,
    openBtn: document.getElementById('openSidebarBtn'),
    closeBtn: document.getElementById('closeSidebarBtn')
});

const drawer = createDrawerController({
    drawer: document.getElementById('inspectorDrawer'),
    drawerBody: document.getElementById('drawerBody'),
    tabCitations: document.getElementById('drawerTabCitations'),
    tabProcedure: document.getElementById('drawerTabProcedure'),
    closeBtn: document.getElementById('closeDrawerBtn'),
    toggleBtn: document.getElementById('drawerToggleBtn')
});

const chat = createChatController({
    chatScroll,
    chatColumn,
    queryInput,
    sendBtn,
    welcomeTemplate,
    drawer,
    getSessionId: () => activeSessionId,
    ensureSessionId,
    setSessionId,
    getMessages: () => activeMessages,
    onFinalLoaded: async (sid, payload) => {
        if (payload?.navigation) {
            updateActiveProcessUI(payload.navigation.process_name, payload.navigation);
        }
        await loadConversation(sid, true, payload?.navigation || null);
    }
});

function renderSidebarItems() {
    renderConversationList({
        convList,
        items: cachedConversations,
        activeSessionId,
        searchQuery: convSearchInput?.value || '',
        onSelect: (sid) => loadConversation(sid),
        onRename: async (item, nextTitle) => {
            const ok = await renameConversation(item.session_id, nextTitle);
            if (!ok) {
                showToast('Could not rename conversation.');
                return false;
            }
            if (item.session_id === activeSessionId) {
                topbarTitle.textContent = nextTitle;
            }
            showToast('Conversation renamed.');
            refreshConversations();
            return true;
        },
        onDelete: async (item) => {
            const confirmed = await askDeleteConfirmation(item.title);
            if (!confirmed) return;
            const ok = await deleteConversation(item.session_id);
            if (!ok) {
                showToast('Could not delete conversation.');
                return;
            }
            showToast('Conversation deleted.');
            if (item.session_id === activeSessionId) startNewChat();
            else refreshConversations();
        }
    });
}

async function refreshConversations() {
    try {
        cachedConversations = await fetchConversations();
        renderSidebarItems();
    } catch (err) {
        console.error('Error refreshing conversations:', err);
    }
}

async function loadConversation(sessionId, force = false, liveNavigation = null) {
    if (chat.getIsStreaming() && !force) return;
    try {
        const data = await fetchConversation(sessionId);
        if (!data) {
            startNewChat();
            return;
        }
        setSessionId(data.session_id);
        topbarTitle.textContent = data.title || 'New Conversation';
        activeMessages = data.messages || [];
        drawer.reset();
        if (!force) {
            lastNavigation = null;
            chat.renderThread();
        }
        updateActiveProcessUI(data.active_process || '', liveNavigation);
        refreshConversations();
        closeMobileSidebar();
    } catch (err) {
        console.error('Error loading conversation:', err);
    }
}

function startNewChat() {
    chat.abortIfStreaming();
    const next = (crypto.randomUUID && crypto.randomUUID()) || String(Date.now());
    setSessionId(next);
    activeMessages = [];
    lastNavigation = null;
    topbarTitle.textContent = 'New Conversation';
    updateActiveProcessUI('', null);
    drawer.reset();
    chat.renderThread();
    refreshConversations();
    queryInput.focus();
}

activeProcessBadge.addEventListener('click', () => drawer.openProcedure());
convSearchInput?.addEventListener('input', renderSidebarItems);
document.getElementById('newChatBtn').addEventListener('click', startNewChat);
document.getElementById('quickNewBtn').addEventListener('click', startNewChat);
queryInput.addEventListener('input', chat.autoResizeInput);
sendBtn.addEventListener('click', chat.sendQuery);
queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        chat.sendQuery();
    }
});

(async () => {
    await refreshConversations();
    if (activeSessionId) {
        await loadConversation(activeSessionId);
    } else {
        chat.renderThread();
    }
})();
