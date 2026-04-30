/**
 * SemantiHire – Frontend JavaScript
 * Handles drag-and-drop uploads, form validation, score animations, and mobile menu.
 */

document.addEventListener('DOMContentLoaded', () => {

    // ============================================================
    // 1. Drag-and-Drop Upload Zone
    // ============================================================
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('resumeFiles');
    const fileList = document.getElementById('fileList');
    const uploadBtn = document.getElementById('uploadBtn');

    if (uploadZone && fileInput) {
        ['dragenter', 'dragover'].forEach(event => {
            uploadZone.addEventListener(event, (e) => {
                e.preventDefault();
                uploadZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach(event => {
            uploadZone.addEventListener(event, (e) => {
                e.preventDefault();
                uploadZone.classList.remove('dragover');
            });
        });

        uploadZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            fileInput.files = dt.files;
            showFileList(dt.files);
        });

        fileInput.addEventListener('change', () => {
            showFileList(fileInput.files);
        });
    }

    function showFileList(files) {
        if (!fileList || !uploadBtn) return;
        if (files.length === 0) {
            fileList.innerHTML = '';
            uploadBtn.style.display = 'none';
            return;
        }

        let html = '<div style="margin-top: 0.5rem;">';
        for (const file of files) {
            const icon = file.name.endsWith('.pdf') ? '📕' : '📘';
            const size = (file.size / 1024).toFixed(1);
            html += `<div style="padding: 0.5rem 0; border-bottom: 1px solid var(--border-glass); font-size: 0.85rem; display: flex; align-items: center; gap: 8px;">
                <span>${icon}</span>
                <span style="font-weight: 600;">${file.name}</span>
                <span style="color: var(--text-muted);">(${size} KB)</span>
            </div>`;
        }
        html += '</div>';
        fileList.innerHTML = html;
        uploadBtn.style.display = 'inline-flex';
    }

    // ============================================================
    // 2. Score Bar Animation
    // ============================================================
    const scoreBars = document.querySelectorAll('.score-bar-fill');
    if (scoreBars.length > 0) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const bar = entry.target;
                    const width = bar.style.width;
                    bar.style.width = '0%';
                    requestAnimationFrame(() => {
                        requestAnimationFrame(() => {
                            bar.style.width = width;
                        });
                    });
                    observer.unobserve(bar);
                }
            });
        }, { threshold: 0.1 });

        scoreBars.forEach(bar => observer.observe(bar));
    }

    // ============================================================
    // 3. Flash Message Auto-Dismiss
    // ============================================================
    const flashes = document.querySelectorAll('.flash');
    flashes.forEach(flash => {
        setTimeout(() => {
            flash.style.transition = 'opacity 0.5s, transform 0.5s';
            flash.style.opacity = '0';
            flash.style.transform = 'translateY(-10px)';
            setTimeout(() => flash.remove(), 500);
        }, 5000);
    });

    // ============================================================
    // 4. Mobile Sidebar Toggle
    // ============================================================
    const sidebar = document.getElementById('sidebar');
    if (sidebar) {
        document.addEventListener('click', (e) => {
            if (sidebar.classList.contains('open') &&
                !sidebar.contains(e.target) &&
                e.target.id !== 'mobileToggle') {
                sidebar.classList.remove('open');
            }
        });
    }

});
