// The Join: animations and small page behaviours.
//
// Put a character in any page or post with an empty div:
//   ::: {data-tj="flight"}      the bot flies across to its star
//   :::
// Other names: swarm, join, thinker, bot.
(function () {
  // SETTINGS
  var SWARM_INNER = 5, SWARM_OUTER = 9;   // bots on each orbit
  var SWARM_SPEED = 26;                   // orbit speed

  var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var NS = 'http://www.w3.org/2000/svg';
  var BODY = '<g fill="var(--j-body)"><rect x="-5" y="-62" width="10" height="124"/>' +
    '<rect x="-35" y="-88" width="32" height="30"/><rect x="3" y="-88" width="32" height="30"/>' +
    '<rect x="-35" y="58" width="32" height="30"/><rect x="3" y="58" width="32" height="30"/><circle r="47"/></g>';
  var BOT = BODY + eye(13, 0, 1, 20);

  function eye(x, y, k, pupilX) {
    return '<g class="tj-lid"><circle class="tj-white" cx="' + x + '" cy="' + y + '" r="' + 27 * k + '" fill="var(--j-eye)"/>' +
      '<circle class="tj-pupil" cx="' + (pupilX === undefined ? x : pupilX) + '" cy="' + y + '" r="' + 15 * k + '" fill="var(--j-amber)"/></g>';
  }
  function draw(host, viewBox, inner) {
    host.classList.add('tj');
    host.setAttribute('aria-hidden', 'true');
    host.innerHTML = '<svg viewBox="' + viewBox + '">' + inner + '</svg>';
    return host.firstChild;
  }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

  // Calls step(seconds) each frame, only while the drawing is on screen.
  function loop(el, step) {
    var on = false, last = 0, id = 0;
    function frame(t) {
      id = 0; if (!on) return;
      step(Math.min((t - last) / 1000, .05)); last = t;
      id = requestAnimationFrame(frame);
    }
    new IntersectionObserver(function (e) {
      on = e[e.length - 1].isIntersecting;
      if (on && !id) { last = performance.now(); id = requestAnimationFrame(frame); }
    }).observe(el);
  }
  function toLocal(svg, e) {
    var r = svg.getBoundingClientRect(), v = svg.viewBox.baseVal;
    return { x: v.x + (e.clientX - r.left) / r.width * v.width, y: v.y + (e.clientY - r.top) / r.height * v.height };
  }

  // SWARM: nobody scripts the paths. Each bot follows three rules: hold your orbit,
  // keep moving, don't crowd a neighbour. The cursor pushes them; clicking the star scatters them.
  function swarm(host) {
    var svg = draw(host, '-150 -145 300 290',
      '<circle class="tj-hit" r="27" fill="var(--j-amber)" stroke="var(--j-body)" stroke-width="2.5" stroke-dasharray="6.5 5.6"/><g></g>');
    var layer = svg.lastChild, bots = [], mouse = null;
    for (var i = 0; i < SWARM_INNER + SWARM_OUTER; i++) {
      var inner = i < SWARM_INNER, R = inner ? 70 : 124;
      var k = inner ? i / SWARM_INNER : (i - SWARM_INNER) / SWARM_OUTER;
      // Start bunched on one side and let the rules spread them out.
      var a = still ? k * 6.2832 : (inner ? 3.1 : -.4) + k * 2.6;
      var g = document.createElementNS(NS, 'g'); g.innerHTML = BOT; layer.appendChild(g);
      bots.push({ g: g, R: R, dir: inner ? -1 : 1, x: Math.cos(a) * R, y: Math.sin(a) * R, vx: 0, vy: 0 });
    }
    function paint() {
      bots.forEach(function (b) {
        b.g.setAttribute('transform', 'translate(' + b.x.toFixed(2) + ' ' + b.y.toFixed(2) + ') rotate(' +
          (Math.atan2(-b.y, -b.x) * 57.2958).toFixed(2) + ') scale(.23)');
      });
    }
    paint(); if (still) return;
    window.addEventListener('pointermove', function (e) { mouse = e.pointerType === 'touch' ? null : toLocal(svg, e); }, { passive: true });
    svg.querySelector('.tj-hit').addEventListener('click', function () {
      bots.forEach(function (b) {
        var r = Math.hypot(b.x, b.y) || 1, p = 120 + Math.random() * 160;
        b.vx += b.x / r * p + (Math.random() - .5) * 160; b.vy += b.y / r * p + (Math.random() - .5) * 160;
      });
    });
    loop(host, function (dt) {
      bots.forEach(function (b) {
        var r = Math.hypot(b.x, b.y) || 1, ux = b.x / r, uy = b.y / r;
        var ax = (-uy * b.dir * SWARM_SPEED - b.vx) * 1.6 - ux * (r - b.R) * 9;   // keep moving, hold the orbit
        var ay = (ux * b.dir * SWARM_SPEED - b.vy) * 1.6 - uy * (r - b.R) * 9;
        bots.forEach(function (o) {                                              // don't crowd
          if (o === b) return;
          var same = o.R === b.R, dx = b.x - o.x, dy = b.y - o.y, d = Math.hypot(dx, dy) || 1, reach = same ? 92 : 48;
          if (d < reach) { var f = (reach - d) * (same ? 1.3 : 3) / d; ax += dx * f; ay += dy * f; }
        });
        if (mouse) {
          var mx = b.x - mouse.x, my = b.y - mouse.y, m = Math.hypot(mx, my) || 1;
          if (m < 60) { ax += mx / m * (60 - m) * 22; ay += my / m * (60 - m) * 22; }
        }
        b.ax = ax; b.ay = ay;
      });
      bots.forEach(function (b) { b.vx += b.ax * dt; b.vy += b.ay * dt; b.x += b.vx * dt; b.y += b.vy * dt; });
      paint();
    });
  }

  // JOIN: two bots push two circles together. Where they overlap turns amber: an inner join.
  function join(host) {
    draw(host, '-320 -90 640 180',
      '<defs><clipPath id="tj-clip"><circle class="tj-c2" r="46"/></clipPath></defs>' +
      '<g clip-path="url(#tj-clip)"><circle class="tj-c1" r="46" fill="var(--j-amber)"/></g>' +
      '<g fill="none" stroke="var(--j-body)" stroke-width="12"><circle class="tj-r1" r="52"/><circle class="tj-r2" r="52"/></g>' +
      '<g class="tj-b1">' + BOT + '</g><g class="tj-b2">' + BOT + '</g>');
    host.classList.add('tj-hit');
    var q = function (s) { return host.querySelector(s); }, t = 0;
    function paint(p, bob, rest) {
      var x = 200 - 174 * p, back = x + 92 + 26 * rest;
      ['.tj-c1', '.tj-r1'].forEach(function (s) { q(s).setAttribute('cx', -x); });
      ['.tj-c2', '.tj-r2'].forEach(function (s) { q(s).setAttribute('cx', x); });
      q('.tj-b1').setAttribute('transform', 'translate(' + -back + ' ' + bob + ') rotate(' + bob * .8 + ') scale(.48)');
      q('.tj-b2').setAttribute('transform', 'translate(' + back + ' ' + -bob + ') rotate(' + (180 + bob * .8) + ') scale(.48)');
    }
    if (still) { paint(1, 0, 1); return; }
    paint(0, 0, 0);
    host.addEventListener('click', function () { t = 0; });
    loop(host, function (dt) {
      t += dt;
      var k = clamp((t - .5) / 2.6, 0, 1), p = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      var rest = clamp((t - 3.2) / .8, 0, 1);
      paint(p, Math.sin(t * 2.2) * 4, rest * (2 - rest));   // once joined, the bots back off and admire it
    });
  }

  // CHARACTERS: each has a head position (hx, hy), an eye size and its own idle movement.
  // Every character blinks, watches the cursor and does something when clicked.
  function limb(d, w) {
    return '<path d="' + d + '" fill="none" stroke="var(--j-body)" stroke-width="' + w + '" stroke-linecap="round" stroke-linejoin="round"/>';
  }
  function bar(x, y, cls) {
    return '<rect class="' + cls + '" x="' + x + '" y="' + y + '" width="30" height="' + (294 - y) + '" rx="4" fill="var(--j-' + (cls ? 'amber' : 'body') + ')"/>';
  }
  var CHARACTERS = {
    bot: {
      viewBox: '-55 -95 110 190', hx: 0, hy: 0, k: 1, rest: { x: -1, y: 0 }, click: .9,
      art: '<g class="tj-me">' + BODY + eye(0, 0, 1) + '</g>',
      move: function (q, t, look, c) {
        var turn = c ? (1 - Math.pow(1 - c, 3)) * 360 : 0;
        q('.tj-me').setAttribute('transform', 'translate(0 ' + (Math.sin(t * 1.7) * 5).toFixed(2) + ') rotate(' + (Math.sin(t * 1.1) * 5 + turn).toFixed(2) + ')');
      }
    },
    // Leans on a bar chart, hand on chin. Click and he has an idea, which lifts the amber bar.
    thinker: {
      viewBox: '50 -54 212 350', hx: 100, hy: 52, k: .894, rest: { x: -.9, y: .15 }, click: 3.2,
      art: bar(150, 150, '') + bar(188, 196, '') + bar(226, 236, 'tj-lift') +
        limb('M108 90 C112 130 106 160 100 190', 15) +
        limb('M100 190 L98 287 L82 287', 15) + limb('M100 190 L126 236 L114 287 L98 287', 15) +
        limb('M110 114 L134 144 L164 145', 11) +
        '<g class="tj-head"><circle cx="100" cy="52" r="42" fill="var(--j-body)"/>' + eye(100, 52, .894) + '</g>' +
        limb('M110 114 L74 146 L84 104', 11) + '<circle cx="84" cy="98" r="9" fill="var(--j-body)"/>' +
        '<g class="tj-dots" fill="var(--j-body)"><circle cx="146" cy="16" r="3.5"/><circle cx="159" cy="0" r="5.5"/><circle cx="180" cy="-23" r="9"/></g>' +
        '<circle class="tj-idea" cx="180" cy="-23" r="0" fill="var(--j-amber)" stroke="var(--j-body)" stroke-width="2.5" stroke-dasharray="6.5 5.4"/>',
      move: function (q, t, look, c, host) {
        q('.tj-head').setAttribute('transform', 'translate(0 ' + (Math.sin(t * 1.4) * 1.2).toFixed(2) + ') rotate(' + (look.x * 3 - look.y * 2 + 2).toFixed(2) + ' 102 92)');
        var dots = host.querySelectorAll('.tj-dots circle'), cyc = t % 5;
        for (var i = 0; i < 3; i++) dots[i].style.opacity = c ? 0 : clamp(Math.min((cyc - .5 - i * .55) * 3, (4.4 - cyc) * 3), 0, 1);
        // the idea pops in with a small overshoot, holds, then shrinks away
        var s = c * 3.2, pop = !c ? 0 : s < .45 ? Math.sin(s / .45 * 2.1) / Math.sin(2.1) : Math.min((3.2 - s) * 4, 1);
        var idea = q('.tj-idea');
        idea.setAttribute('r', (Math.max(pop, 0) * 26).toFixed(2));
        idea.style.display = pop > .02 ? '' : 'none';
        idea.setAttribute('transform', 'rotate(' + (t * 20).toFixed(1) + ' 180 -23)');
        // the amber bar follows the idea up, then settles back
        var up = !c ? 0 : clamp(Math.min((s - .35) / .7, (3.2 - s) / .6), 0, 1), h = 58 + 150 * up * up * (3 - 2 * up);
        q('.tj-lift').setAttribute('y', (294 - h).toFixed(2));
        q('.tj-lift').setAttribute('height', h.toFixed(2));
      },
      lookOnClick: { x: .65, y: -.75 }
    }
  };
  function character(name) {
    return function (host) {
      var C = CHARACTERS[name], svg = draw(host, C.viewBox, C.art), q = function (s) { return host.querySelector(s); };
      var t = 0, c = 0, look = { x: C.rest.x, y: C.rest.y }, want = C.rest, blink = 3;
      host.classList.add('tj-hit');
      function paint() {
        [['.tj-white', 13], ['.tj-pupil', 20]].forEach(function (p) {
          q(p[0]).setAttribute('cx', (C.hx + look.x * p[1] * C.k).toFixed(2));
          q(p[0]).setAttribute('cy', (C.hy + look.y * p[1] * C.k).toFixed(2));
        });
      }
      paint(); C.move(q, 4, look, 0, host);
      if (still) return;
      window.addEventListener('pointermove', function (e) {
        var p = toLocal(svg, e), x = p.x - C.hx, y = p.y - C.hy, d = Math.hypot(x, y), s = Math.min(d / 40, 1) / (d || 1);
        want = { x: x * s, y: y * s };
      }, { passive: true });
      host.addEventListener('click', function () { if (!c) c = .001; });
      loop(host, function (dt) {
        t += dt;
        var f = Math.min(dt * 9, 1), to = c && C.lookOnClick || want;
        look.x += (to.x - look.x) * f; look.y += (to.y - look.y) * f; paint();
        if (c) { c += dt / C.click; if (c >= 1) c = 0; }
        C.move(q, t, look, c, host);
        blink -= dt; if (blink < -.16) blink = 2.5 + Math.random() * 3.5;
        var open = Math.max(blink < 0 ? Math.abs(blink + .08) / .08 : 1, .06), y = C.hy + look.y * 13 * C.k;
        q('.tj-lid').setAttribute('transform', 'translate(0 ' + (y * (1 - open)).toFixed(2) + ') scale(1 ' + open.toFixed(2) + ')');
      });
    };
  }

  // FLIGHT: the bot crosses the gap between two paragraphs and parks beside its star.
  // Flies when scrolled into view, when clicked, and when the reader switches light/dark.
  function flight(host) {
    host.classList.add('tj-flight');
    host.setAttribute('aria-hidden', 'true');
    host.innerHTML =
      '<div class="tj-star"><svg viewBox="-37 -37 74 74"><circle r="33" fill="var(--j-amber)" stroke="var(--j-body)" stroke-width="3" stroke-dasharray="8 6.8"/></svg></div>' +
      '<div class="tj-track"><div class="tj-flyer"><svg viewBox="-50 -92 100 184">' + BOT + '</svg></div></div>';
    function fly() { host.classList.remove('tj-fly'); void host.offsetWidth; host.classList.add('tj-fly'); }
    host.querySelector('.tj-flyer').addEventListener('click', fly);
    var away = true, dark = isDark();
    new IntersectionObserver(function (es) {
      var r = es[es.length - 1].intersectionRatio;
      if (r >= .6 && away) { away = false; fly(); }
      if (r === 0) away = true;
    }, { threshold: [0, .6] }).observe(host);
    new MutationObserver(function () { if (isDark() !== dark) { dark = !dark; fly(); } })
      .observe(document.body, { attributes: true, attributeFilter: ['class'] });
  }
  function isDark() { return document.body.classList.contains('quarto-dark'); }

  // WORK HISTORY: reads the dates from the list on the author page and draws the timeline.
  function workHistory(sec) {
    var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    var d = new Date(), now = d.getFullYear() * 12 + d.getMonth();
    function make(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; }
    function month(s) { var p = s.split('-'); return p[0] * 12 + (+p[1]) - 1; }
    function label(m) { return MONTHS[m % 12] + ' ' + Math.floor(m / 12); }
    function span(n) {
      var y = Math.floor(n / 12), m = n % 12, out = [];
      if (y) out.push(y + (y > 1 ? ' yrs' : ' yr'));
      if (m) out.push(m + (m > 1 ? ' mos' : ' mo'));
      return out.join(' ');
    }
    var jobs = [].map.call(sec.querySelectorAll('li[data-start]'), function (li) {
      return { li: li, a: month(li.dataset.start), end: li.dataset.end, b: (li.dataset.end ? month(li.dataset.end) : now) + 1 };   // the last month counts
    });
    var from = Math.min.apply(null, jobs.map(function (j) { return j.a; })) - 2, width = (now + 1 - from) * 1.03, ticks = [];
    function pct(m) { return ((m - from) / width * 100).toFixed(2) + '%'; }
    var years = make('div', 'wh-years'); years.setAttribute('aria-hidden', 'true');
    for (var y = Math.ceil(from / 12); y * 12 <= now; y++) {
      ticks.push(y * 12);
      var s = make('span', '', String(y)); s.style.left = pct(y * 12); years.appendChild(s);
    }
    jobs.forEach(function (j, i) {
      j.li.querySelector('.wh-when').textContent = label(j.a) + ' \u2013 ' + (j.end ? label(j.b - 1) : 'Present') + ' \u00b7 ' + span(j.b - j.a);
      var plot = make('div', 'wh-plot'), bar = make('div', 'wh-bar');
      plot.setAttribute('aria-hidden', 'true');
      ticks.forEach(function (t) { var l = make('i'); l.style.left = pct(t); plot.appendChild(l); });
      bar.style.left = pct(j.a); bar.style.width = pct(from + j.b - j.a);
      bar.style.transitionDelay = (jobs.length - 1 - i) * .6 + 's';   // oldest job draws first
      if (!j.end) j.li.classList.add('wh-now');
      plot.appendChild(bar); j.li.appendChild(plot);
    });
    var list = sec.querySelector('ol');
    list.parentNode.insertBefore(years, list);
    var io = new IntersectionObserver(function (e) {
      if (e[e.length - 1].isIntersecting) { sec.classList.add('wh-go'); io.disconnect(); }
    }, { threshold: .3 });
    io.observe(list);
  }

  // SHARE LINKS under each post
  function share(box) {
    var link = document.querySelector('link[rel=canonical]'), url = link ? link.href : location.href.split(/[?#]/)[0];
    var u = encodeURIComponent(url), t = encodeURIComponent(box.dataset.title || document.title);
    var to = {
      linkedin: 'https://www.linkedin.com/sharing/share-offsite/?url=' + u,
      facebook: 'https://www.facebook.com/sharer/sharer.php?u=' + u,
      x: 'https://x.com/intent/tweet?url=' + u + '&text=' + t,
      email: 'mailto:?subject=' + t + '&body=' + u
    };
    box.querySelectorAll('a[data-share]').forEach(function (a) { a.href = to[a.dataset.share]; });
    var copy = box.querySelector('button');
    copy.addEventListener('click', function () {
      navigator.clipboard.writeText(url).then(function () {
        copy.firstChild.textContent = 'Copied'; setTimeout(function () { copy.firstChild.textContent = 'Copy'; }, 1600);
      });
    });
  }

  function start() {
    var make = { swarm: swarm, join: join, thinker: character('thinker'), bot: character('bot'), flight: flight };
    document.querySelectorAll('[data-tj]').forEach(function (el) { var f = make[el.dataset.tj]; if (f) f(el); });
    document.querySelectorAll('.wh').forEach(workHistory);
    document.querySelectorAll('.j-share').forEach(share);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
