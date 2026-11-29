/* Scene viewers and table highlighting. No dependencies. */

(function () {
  'use strict';

  /* -------- paged viewer: arrows + tab buttons swap one or more images -------- */
  function makeViewer(cfg) {
    var tabsEl = document.getElementById(cfg.tabs);
    if (!tabsEl) return;

    var index = 0;
    var buttons = cfg.items.map(function (item, i) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'scene-tab';
      b.textContent = item.label;
      b.addEventListener('click', function () { go(i); });
      tabsEl.appendChild(b);
      return b;
    });

    function go(i) {
      index = (i + cfg.items.length) % cfg.items.length;
      var item = cfg.items[index];
      Object.keys(cfg.targets).forEach(function (key) {
        var el = document.getElementById(cfg.targets[key]);
        if (el) el.src = item[key];
      });
      buttons.forEach(function (b, k) {
        b.classList.toggle('is-active', k === index);
      });
      if (cfg.onChange) cfg.onChange(index, item);
    }

    var prev = document.getElementById(cfg.prev);
    var next = document.getElementById(cfg.next);
    if (prev) prev.addEventListener('click', function () { go(index - 1); });
    if (next) next.addEventListener('click', function () { go(index + 1); });

    go(0);
  }

  /* -------- two independent axes selecting one image between them -------- */
  function makeAxisViewer(cfg) {
    var img = document.getElementById(cfg.target);
    if (!img) return;
    var picked = cfg.axes.map(function () { return 0; });

    var buttons = cfg.axes.map(function (axis, ai) {
      var host = document.getElementById(axis.tabs);
      return axis.labels.map(function (label, i) {
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'scene-tab';
        b.textContent = label;
        b.addEventListener('click', function () { picked[ai] = i; update(); });
        host.appendChild(b);
        return b;
      });
    });

    function update() {
      img.src = cfg.src.apply(null, picked);
      if (cfg.onUpdate) cfg.onUpdate.apply(null, picked);
      buttons.forEach(function (row, ai) {
        row.forEach(function (b, i) { b.classList.toggle('is-active', picked[ai] === i); });
      });
    }
    update();
  }

  /* -------- wide / phone video variants: fetch and play only the visible one --------
     Such videos carry data-autoplay and preload="none" instead of autoplay, so the
     version hidden by .only-wide / .only-narrow is never downloaded. */
  var PHONE = window.matchMedia ? window.matchMedia('(max-width: 640px)') : null;
  function playVisibleVideos() {
    Array.prototype.forEach.call(document.querySelectorAll('video[data-autoplay]'), function (v) {
      if (v.offsetParent !== null) {               // null while it or an ancestor is display:none
        v.preload = 'auto';
        var p = v.play();
        if (p && p.catch) p.catch(function () {});  // e.g. autoplay refused in low-power mode
      } else if (!v.paused) {
        v.pause();
      }
    });
  }

  /* ---------------- best / second-best marking ---------------- */
  function highlightTable(table) {
    var headers = Array.prototype.slice.call(table.querySelectorAll('thead th'));
    var rows = Array.prototype.slice.call(table.querySelectorAll('tbody tr'));

    headers.forEach(function (th, col) {
      var dir = th.getAttribute('data-dir');
      if (!dir) return;

      var entries = [];
      rows.forEach(function (row) {
        var cell = row.children[col];
        if (!cell) return;
        var val = parseFloat(cell.textContent);
        if (!isNaN(val)) entries.push({ cell: cell, val: val });
      });
      if (entries.length < 2) return;

      entries.sort(function (a, b) {
        return dir === 'lower' ? a.val - b.val : b.val - a.val;
      });
      entries[0].cell.classList.add('best');
      if (entries.length > 2) entries[1].cell.classList.add('second');
    });
  }

  var ASSET_V = '?v=21';

  var SCENES = [
    { label: 'Cat', key: 'scene29' },
    { label: 'Bowl', key: 'scene41' },
    { label: 'Case', key: 'scene152' },
    { label: 'Foil', key: 'scene130' },
    { label: 'Owl', key: 'scene1' }
  ];

  // The comparison figures are cut into label-free pieces (labels are HTML text):
  // one image per method row of the PBR table, one per relighting tile.
  // key -> id suffix of the <img>, e.g. 'dr' -> resPbrDr / resRelDr
  var PBR_ROWS = ['ours', 'lino', 'dr', 'rgbx'];
  var RELIGHT_TILES = ['target', 'ours', 'lino', 'dr', 'rgbx'];
  function idSuffix(key) { return key.charAt(0).toUpperCase() + key.slice(1); }

  // environment names of the four lighting sets, left to right in each grid
  var ENV_NAMES = [
    ['Hall', 'Forest', 'Depot', 'Sunflowers', 'Workshop'],
    ['Museum', 'Fireplace', 'Bund', 'Dawn', 'Cinema'],
    ['Garden', 'Sunset', 'Studio', 'Alley', 'Dusk'],
    ['Chapel', 'Sunrise', 'Sky', 'Lab', 'Esplanade']
  ];

  document.addEventListener('DOMContentLoaded', function () {
    var targets = {};
    PBR_ROWS.forEach(function (k) { targets['pbr_' + k] = 'resPbr' + idSuffix(k); });
    RELIGHT_TILES.forEach(function (k) { targets['rel_' + k] = 'resRel' + idSuffix(k); });
    makeViewer({
      tabs: 'resTabs', prev: 'resPrev', next: 'resNext',
      targets: targets,
      items: SCENES.map(function (s) {
        var item = { label: s.label };
        var base = './static/image/results/' + s.key;
        PBR_ROWS.forEach(function (k) { item['pbr_' + k] = base + '_pbr_' + k + '.webp' + ASSET_V; });
        RELIGHT_TILES.forEach(function (k) { item['rel_' + k] = base + '_relight_' + k + '.webp' + ASSET_V; });
        return item;
      })
    });

    makeAxisViewer({
      target: 'envImg',
      axes: [
        { tabs: 'envObjTabs', labels: ['Set 1', 'Set 2', 'Set 3'] },
        { tabs: 'envLightTabs', labels: ['Set 1', 'Set 2', 'Set 3', 'Set 4'] }
      ],
      src: function (o, l) {
        return './static/image/envgrid/o' + (o + 1) + '_l' + (l + 1) + '_tiles.webp' + ASSET_V;
      },
      onUpdate: function (o, l) {
        var cols = document.getElementById('envCols');
        if (!cols) return;
        cols.innerHTML = '';
        ENV_NAMES[l].forEach(function (name) {
          var s = document.createElement('span');
          s.textContent = name;
          cols.appendChild(s);
        });
      }
    });

    Array.prototype.slice.call(document.querySelectorAll('table.res-table'))
      .forEach(highlightTable);

    playVisibleVideos();
    if (PHONE) {
      if (PHONE.addEventListener) PHONE.addEventListener('change', playVisibleVideos);
      else if (PHONE.addListener) PHONE.addListener(playVisibleVideos);   // older Safari
    }
  });
})();
