'use strict';
const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const lang = () => document.documentElement.lang;
const t = (en,vi) => lang() === 'vi' ? vi : en;
function setLanguage(value) {
  document.documentElement.lang = value === 'vi' ? 'vi' : 'en';
  all('[data-lang]').forEach(b => b.setAttribute('aria-pressed',b.dataset.lang === lang()));
  all('[data-en]').forEach(b => {
    b.setAttribute('aria-label',b.dataset[lang()]);
    b.title = b.dataset[lang()];
  });
  renderDemo();
}
all('[data-lang]').forEach(b => b.onclick = () => {
  setLanguage(b.dataset.lang);
  try { localStorage.setItem('site_lang',lang()); } catch {}
});
const demo = $('#demo');
function renderDemo() {
  const pasture = demo.dataset.scene === 'a', heat = demo.dataset.mode === 'drift';
  $('.tag.right').textContent = heat ? t('DAG drift','Độ lệch DAG') : 'DAG';
  $('#scene').textContent = 'COCO #' + (pasture ? '44699' : '15338');
  $('#observation').textContent = heat
    ? (pasture ? t('Drift inside boxes 0.27 · Background 0.35','Trong khung 0,27 · Nền 0,35')
               : t('Drift inside boxes 0.26 · Background 0.24','Trong khung 0,26 · Nền 0,24'))
    : (pasture ? t('Sheep labeled as cows and an elephant.','Cừu bị nhận nhầm thành bò và voi.')
               : t('Buses labeled as trains.','Xe buýt bị nhận nhầm thành tàu hỏa.'));
  all('.tools [data-mode]').forEach(b => b.setAttribute('aria-pressed',b.dataset.mode === demo.dataset.mode));
}
$('#split').oninput = e => {
  const value = Number(e.target.value);
  $('.compare').style.setProperty('--cut',value+'%');
  $('.tag.left').hidden = value < 23;
  $('.tag.right').hidden = value > 74;
};
all('.tools [data-mode]').forEach(b => b.onclick = () => { demo.dataset.mode = b.dataset.mode; renderDemo(); });
$('#back-scene').onclick = $('#next-scene').onclick = () => {
  demo.dataset.scene = demo.dataset.scene === 'a' ? 'b' : 'a';
  renderDemo();
};
const dialog = $('dialog');
function enlarge(image,caption) {
  $('#full-image').src = image;
  $('#full-image').alt = caption;
  $('#viewer-title').textContent = caption;
  dialog.showModal();
}
$('#view-demo').onclick = () => enlarge('assets/images/fig_qualitative_dag_tog_dilution.png',t('Figure 5 · DAG, TOG and encoder BCE','Hình 5 · DAG, TOG và BCE ở encoder'));
all('.figure-open').forEach(b => b.onclick = () => enlarge(b.dataset.image,b.closest('figure').querySelector('h3').innerText));
$('#close').onclick = () => dialog.close();
dialog.onclick = e => { if(e.target === dialog)dialog.close(); };
$('#copy-bib').onclick = async () => {
  const code = $('#bibtex-code');
  let copied = false;
  try { await navigator.clipboard.writeText(code.textContent); copied = true; }
  catch {
    const selection = window.getSelection();
    selection.selectAllChildren(code);
    try { copied = document.execCommand('copy'); } catch {}
    if (copied) selection.removeAllRanges();
  }
  $('#copy-status').textContent = copied ? t('BibTeX copied.','Đã sao chép BibTeX.') : t('Text selected. Press Ctrl+C or ⌘C.','Đã chọn văn bản. Nhấn Ctrl+C hoặc ⌘C.');
};
try { setLanguage(localStorage.getItem('site_lang')); } catch { setLanguage('en'); }
