(() => {
  const lines = document.querySelectorAll('[data-epoch-status]');
  if (!lines.length) return;

  function hide() {
    lines.forEach(line => { line.hidden = true; });
  }

  async function refresh() {
    try {
      const response = await fetch('/public/epoch-status.json', {
        cache: 'no-store',
        signal: AbortSignal.timeout(10000)
      });
      if (!response.ok) throw new Error('Unavailable');
      const status = await response.json();
      if (status.schema !== 'sn120-epoch-status-v1' || typeof status.text !== 'string') {
        hide();
        return;
      }
      const generated = Date.parse(status.generated_at);
      if (!Number.isFinite(generated) || Date.now() - generated > 600000 || generated > Date.now() + 60000) {
        hide();
        return;
      }
      const updated = new Intl.DateTimeFormat('en', {
        hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC'
      }).format(new Date(generated));
      lines.forEach(line => {
        line.replaceChildren(document.createTextNode(status.text + ' '));
        const time = document.createElement('time');
        time.dateTime = status.generated_at;
        time.textContent = `updated ${updated} UTC`;
        line.append(time);
        line.hidden = false;
      });
    } catch {
      lines.forEach(line => { line.hidden = true; });
    }
  }

  refresh();
  setInterval(refresh, 60000);
})();
