// 0xReviewer project page: display lettering fit, the decorative ASCII fields of the 0xClaw
// site family, the hero stages, the click-to-play video and the case picker. Without JavaScript
// the hero shows its first stage, the video poster is a link to YouTube and the four cases are
// listed in order.
(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const forced = matchMedia('(forced-colors: active)');

  // Condense display lettering that is wider than its heading, keeping the cap height.
  const blocks = [...document.querySelectorAll('.claw-heading, .title-name')];
  function fit() {
    for (const block of blocks) {
      const rows = [...block.querySelectorAll('.lettering')];
      rows.forEach(row => row.style.removeProperty('--fit'));
      const size = parseFloat(getComputedStyle(block).fontSize) || 0;
      let scale = 1;
      for (const row of rows) {
        const slant = row.closest('.claw-accent') ? size * 0.3 : 0;
        const room = block.clientWidth - slant - 4;
        if (row.offsetWidth > 0 && row.offsetWidth > room) scale = Math.min(scale, room / row.offsetWidth);
      }
      if (scale < 1) rows.forEach(row => row.style.setProperty('--fit', scale.toFixed(3)));
    }
  }
  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(fit);
    blocks.forEach(block => observer.observe(block));
  } else {
    addEventListener('resize', fit);
  }
  if (document.fonts) document.fonts.ready.then(fit);
  fit();

  // A drifting field of ASCII marks behind a section; it fades out under the text.
  function asciiField(canvas) {
    const host = canvas.parentElement;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const marks = '.,:;+=x*';
    const quietSelector = canvas.dataset.quiet || '';
    const strong = host.classList.contains('hero');
    const pointer = { x: -1e4, y: -1e4 };
    let width = 0, height = 0, ink = '201,180,228', masks = [];
    let visible = false, raf = 0, last = 0, time = strong ? 0 : 14;
    // A field stops for good once its canvas leaves the page (the video poster does on play).
    const running = () => canvas.isConnected && visible && !document.hidden && !reduced.matches && !forced.matches;

    function quiet(x, y) {
      let level = 1;
      for (const box of masks) {
        const dx = Math.max(box.left - x, 0, x - box.right);
        const dy = Math.max(box.top - y, 0, y - box.bottom);
        level *= 1 - 0.97 * Math.exp(-(dx * dx + dy * dy) / 1100);
      }
      return level;
    }
    function draw() {
      ctx.clearRect(0, 0, width, height);
      if (forced.matches || !canvas.isConnected) return;
      ctx.font = '12px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'center';
      for (let y = 14; y < height; y += 16) {
        for (let x = 8; x < width; x += 12) {
          const wave = Math.sin(x * 0.012 + y * 0.007 + time * 0.27) +
            0.6 * Math.cos(y * 0.018 - x * 0.008 - time * 0.2) +
            0.3 * Math.sin(x * 0.029 + y * 0.021 + time * 0.1);
          const band = Math.max(0, 1 - Math.abs(wave - 0.5) * 1.6);
          const near = Math.exp(-((x - pointer.x) ** 2 + (y - pointer.y) ** 2) / 4200);
          if (band <= 0 && near < 0.05) continue;
          const pulse = Math.pow(Math.max(0, Math.sin(x * 0.008 - y * 0.011 - time * 0.6)), 10);
          const edge = Math.min(1, y / 36, (height - y) / 42, (width - x) / 65);
          const alpha = ((strong ? 0.6 : 0.44) * band + 0.18 * near + 0.18 * pulse * band) * quiet(x, y) * edge;
          if (alpha < 0.025) continue;
          ctx.fillStyle = `rgba(${pulse > 0.6 ? '166,212,229' : ink},${alpha.toFixed(3)})`;
          ctx.fillText(marks[Math.min(marks.length - 1, Math.floor((band * 0.8 + near * 0.2) * marks.length))], x, y);
        }
      }
    }
    function measure() {
      width = host.clientWidth;
      height = host.clientHeight;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ink = getComputedStyle(host).getPropertyValue('--ascii-ink').trim() || ink;
      const origin = host.getBoundingClientRect();
      masks = quietSelector ? [...host.querySelectorAll(quietSelector)].map(el => {
        const r = el.getBoundingClientRect();
        return { left: r.left - origin.left - 10, right: r.right - origin.left + 10,
          top: r.top - origin.top - 8, bottom: r.bottom - origin.top + 8 };
      }) : [];
      draw();
    }
    function tick(now) {
      raf = 0;
      if (!running()) return;
      if (now - last > 65) {
        time += Math.min((now - last) / 1000, 0.12);
        last = now;
        draw();
      }
      raf = requestAnimationFrame(tick);
    }
    function sync() {
      cancelAnimationFrame(raf);
      raf = 0;
      last = performance.now();
      draw();
      if (running()) raf = requestAnimationFrame(tick);
    }
    if ('ResizeObserver' in window) {
      const observer = new ResizeObserver(measure);
      observer.observe(host);
      if (quietSelector) host.querySelectorAll(quietSelector).forEach(el => observer.observe(el));
    } else {
      addEventListener('resize', measure);
    }
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(entries => { visible = entries[0].isIntersecting; sync(); }).observe(host);
    } else {
      visible = true;
    }
    host.addEventListener('pointermove', event => {
      const r = host.getBoundingClientRect();
      pointer.x = event.clientX - r.left;
      pointer.y = event.clientY - r.top;
    }, { passive: true });
    host.addEventListener('pointerleave', () => { pointer.x = pointer.y = -1e4; });
    reduced.addEventListener('change', sync);
    forced.addEventListener('change', sync);
    document.addEventListener('visibilitychange', sync);
    if (document.fonts) document.fonts.ready.then(measure);
    measure();
    sync();
  }
  document.querySelectorAll('.ascii-backdrop').forEach(asciiField);

  // The mascot redrawn from its own pixels as ASCII marks, with a slow diagonal sweep.
  (() => {
    const figure = document.querySelector('.ascii-mascot');
    if (!figure) return;
    const canvas = figure.querySelector('canvas');
    const source = figure.querySelector('img');
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const size = 360, cols = 72, rows = 60;
    const marks = '.,:;+=x*#';
    const cells = [];
    const pointer = { x: -1e4, y: -1e4 };
    let ready = false, visible = false, raf = 0, last = 0, time = 0;

    function draw() {
      if (!ready) return;
      ctx.clearRect(0, 0, size, size);
      ctx.font = '600 7px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const still = reduced.matches;
      for (const cell of cells) {
        const sweep = still ? 0 : Math.exp(-((((cell.x + cell.y * 0.6) - ((time * 50) % 760 - 160)) / 55) ** 2));
        const near = still ? 0 : Math.exp(-((cell.x - pointer.x) ** 2 + (cell.y - pointer.y) ** 2) / 3000);
        const breath = still ? 0 : 0.04 * Math.sin(time * 1.2 + cell.y * 0.02);
        ctx.fillStyle = `rgba(${cell.color},${Math.min(1, cell.alpha + sweep * 0.16 + near * 0.2 + breath).toFixed(3)})`;
        ctx.fillText(cell.mark, cell.x, cell.y);
      }
    }
    function tick(now) {
      raf = 0;
      if (!ready || !visible || document.hidden || reduced.matches || forced.matches) return;
      if (now - last > 65) {
        time += Math.min((now - last) / 1000, 0.12);
        last = now;
        draw();
      }
      raf = requestAnimationFrame(tick);
    }
    function sync() {
      cancelAnimationFrame(raf);
      raf = 0;
      last = performance.now();
      draw();
      if (ready && visible && !document.hidden && !reduced.matches && !forced.matches) raf = requestAnimationFrame(tick);
    }
    function resize() {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(figure.clientWidth * ratio);
      canvas.height = Math.round(figure.clientHeight * ratio);
      ctx.setTransform(canvas.width / size, 0, 0, canvas.height / size, 0, 0);
      draw();
    }
    function sample() {
      if (ready || !source.naturalWidth) return;
      const grid = document.createElement('canvas');
      grid.width = cols;
      grid.height = rows;
      const pixels = grid.getContext('2d', { willReadFrequently: true });
      if (!pixels) return;
      let data;
      try {
        pixels.drawImage(source, 0, 0, cols, rows);
        data = pixels.getImageData(0, 0, cols, rows).data;
      } catch (error) {
        return; // A file:// preview taints the canvas; keep the plain image.
      }
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < cols; x++) {
          const i = (y * cols + x) * 4;
          const r = data[i], g = data[i + 1], b = data[i + 2], a = data[i + 3];
          if (a < 100) continue;
          const value = Math.max(r, g, b) / 255;
          const gold = r > b * 1.3 && g > b * 1.2;
          const cyan = g > r * 1.3 && b > r * 1.3 && g > 110;
          cells.push({
            x: (x + 0.5) * size / cols,
            y: (y + 0.5) * size / rows,
            mark: marks[Math.min(marks.length - 1, Math.floor(value * (marks.length - 1)))],
            color: gold ? '232,200,130' : cyan ? '158,229,239' : '206,184,240',
            alpha: (0.14 + 0.86 * Math.pow(value, 0.72)) * a / 255,
          });
        }
      }
      ready = true;
      resize();
      figure.classList.add('is-ready');
      sync();
    }
    if (source.complete) sample();
    else source.addEventListener('load', sample, { once: true });
    if ('ResizeObserver' in window) new ResizeObserver(resize).observe(figure);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(entries => { visible = entries[0].isIntersecting; sync(); }).observe(figure);
    } else {
      visible = true;
    }
    figure.addEventListener('pointermove', event => {
      const r = figure.getBoundingClientRect();
      pointer.x = (event.clientX - r.left) / r.width * size;
      pointer.y = (event.clientY - r.top) / r.height * size;
    }, { passive: true });
    figure.addEventListener('pointerleave', () => { pointer.x = pointer.y = -1e4; });
    reduced.addEventListener('change', sync);
    forced.addEventListener('change', sync);
    document.addEventListener('visibilitychange', sync);
  })();

  // Hero stages: the picture moves on every five seconds while the figure is on screen. It holds
  // while the pointer or keyboard focus is on the figure, stays put once a visitor picks a stage,
  // and does not move under reduced motion.
  document.querySelectorAll('.hero-art').forEach(art => {
    const buttons = [...art.querySelectorAll('[data-stage-button]')];
    const layers = [...art.querySelectorAll('[data-stage]')];
    if (!buttons.length) return;
    let current = 0, timer = 0, ready = false, holding = false, picked = false, inView = true;
    function select(index) {
      current = index;
      buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
      layers.forEach(layer => {
        const on = Number(layer.dataset.stage) === index;
        layer.classList.toggle('is-active', on);
        if (on) layer.removeAttribute('aria-hidden');
        else layer.setAttribute('aria-hidden', 'true');
      });
    }
    function schedule() {
      clearTimeout(timer);
      if (ready && !picked && !holding && inView && !document.hidden && !reduced.matches) {
        timer = setTimeout(() => { select((current + 1) % buttons.length); schedule(); }, 5000);
      }
    }
    buttons.forEach((button, i) => button.addEventListener('click', () => {
      picked = true;
      select(i);
      schedule();
    }));
    art.addEventListener('pointerenter', () => { holding = true; schedule(); });
    art.addEventListener('pointerleave', () => { holding = art.contains(document.activeElement); schedule(); });
    art.addEventListener('focusin', () => { holding = true; schedule(); });
    art.addEventListener('focusout', () => requestAnimationFrame(() => {
      holding = art.matches(':hover') || art.contains(document.activeElement);
      schedule();
    }));
    document.addEventListener('visibilitychange', schedule);
    reduced.addEventListener('change', schedule);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(entries => { inView = entries[0].isIntersecting; schedule(); }, { threshold: 0.15 }).observe(art);
    }
    Promise.all([...art.querySelectorAll('img')].map(img => img.decode().catch(() => {})))
      .then(() => { ready = true; schedule(); });
    art.classList.add('is-enhanced');
  });

  // Video: nothing loads from YouTube until the poster is pressed; then the poster gives way to
  // the privacy-enhanced player. A modified click (new tab, new window) keeps the plain link.
  document.querySelectorAll('.film-poster[data-youtube]').forEach(poster => {
    poster.addEventListener('click', event => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const frame = document.createElement('div');
      frame.className = 'film-frame';
      const player = document.createElement('iframe');
      player.src = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(poster.dataset.youtube)}?autoplay=1&rel=0`;
      player.title = '0xReviewer overview video';
      player.allow = 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share';
      player.referrerPolicy = 'strict-origin-when-cross-origin';
      player.allowFullscreen = true;
      frame.append(player);
      poster.replaceWith(frame);
      player.focus();
    });
  });

  // Case picker: tabs with arrow-key, Home and End support; one case shows at a time.
  document.querySelectorAll('.case-viewer').forEach(viewer => {
    const tabs = [...viewer.querySelectorAll('[role="tab"]')];
    const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
    if (!tabs.length || panels.some(panel => !panel)) return;
    function select(index, focus) {
      tabs.forEach((tab, i) => {
        const on = i === index;
        tab.setAttribute('aria-selected', String(on));
        tab.tabIndex = on ? 0 : -1;
        panels[i].hidden = !on;
      });
      if (focus) tabs[index].focus();
    }
    panels.forEach((panel, i) => {
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', tabs[i].id);
    });
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => select(i, false));
      tab.addEventListener('keydown', event => {
        const keys = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 };
        if (!(event.key in keys)) return;
        event.preventDefault();
        select((keys[event.key] + tabs.length) % tabs.length, true);
      });
    });
    select(0, false);
    viewer.classList.add('is-enhanced');
  });
})();
