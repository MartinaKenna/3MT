// Paste this into the browser Console (F12 -> Console tab) while on the Virtuale
// course page (https://virtuale.unibo.it/course/view.php?id=79354), already logged in.
// It downloads every "mod/resource" file (lesson slides, PDFs) linked on the page.
// Your browser may ask to allow multiple downloads -- click Allow.

(async () => {
  const seen = new Set();
  const links = [...document.querySelectorAll('a[href*="mod/resource/view.php"]')]
    .filter(a => {
      if (seen.has(a.href)) return false;
      seen.add(a.href);
      return true;
    })
    .map(a => ({ href: a.href, name: a.textContent.trim().replace(/\s+/g, ' ') }));

  console.log(`Found ${links.length} resource links. Starting downloads...`);

  function sanitize(name) {
    return name.replace(/[\\/:*?"<>|]/g, '_').slice(0, 120);
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  function extFromContentType(ct) {
    if (!ct) return '.pdf';
    if (ct.includes('pdf')) return '.pdf';
    if (ct.includes('presentation') || ct.includes('powerpoint')) return '.pptx';
    if (ct.includes('msword') || ct.includes('wordprocessingml')) return '.docx';
    if (ct.includes('zip')) return '.zip';
    return '.pdf';
  }

  for (const [i, { href, name }] of links.entries()) {
    try {
      let res = await fetch(href, { credentials: 'include' });
      let ct = res.headers.get('content-type') || '';

      if (ct.includes('text/html')) {
        // Moodle showed an interstitial page instead of auto-redirecting to the file.
        // Look for the real file link (pluginfile.php) inside it.
        const html = await res.text();
        const doc = new DOMParser().parseFromString(html, 'text/html');
        const fileLink = doc.querySelector('a[href*="pluginfile.php"], iframe[src*="pluginfile.php"], object[data*="pluginfile.php"]');
        const realUrl = fileLink ? (fileLink.href || fileLink.src || fileLink.data) : null;
        if (!realUrl) {
          console.warn(`[skip] No downloadable file found for: ${name} (${href})`);
          continue;
        }
        res = await fetch(realUrl, { credentials: 'include' });
        ct = res.headers.get('content-type') || '';
      }

      const blob = await res.blob();
      const ext = extFromContentType(ct);
      const filename = sanitize(name) + (sanitize(name).match(/\.\w{2,4}$/) ? '' : ext);
      triggerDownload(blob, filename);
      console.log(`[${i + 1}/${links.length}] downloaded: ${filename}`);
    } catch (e) {
      console.error(`[error] ${name}:`, e);
    }
    await new Promise(r => setTimeout(r, 700)); // stagger to avoid popup blocking / rate limits
  }

  console.log('Done. Check your Downloads folder.');
})();
