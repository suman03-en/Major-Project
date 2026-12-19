export function renderSafeMarkdown(md) {
    if (typeof marked !== 'undefined' && typeof DOMPurify !== 'undefined') {
        const cleanHtml = DOMPurify.sanitize(marked.parse(md || ''));
        const container = document.createElement('div');
        container.innerHTML = cleanHtml;
        container.querySelectorAll('table').forEach((table) => {
            const wrapper = document.createElement('div');
            wrapper.className = 'table-wrapper';
            wrapper.setAttribute('tabindex', '0');
            wrapper.setAttribute('role', 'region');
            wrapper.setAttribute('aria-label', 'Structured legal breakdown');
            table.parentNode.insertBefore(wrapper, table);
            wrapper.appendChild(table);
        });
        return container.innerHTML;
    }
    const div = document.createElement('div');
    div.textContent = md || '';
    return div.innerHTML.replace(/\n/g, '<br>');
}
