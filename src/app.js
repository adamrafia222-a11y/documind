'use strict';
/* DocuMind front end (look and feel of the "test" project, wired to the DocuMind API).
   Endpoints used: POST /extract, GET /health, /auth/register|login|logout|me, GET /history, GET|DELETE /history/{id}, GET /scans/{id}/image. */

const $ = id => document.getElementById(id);
const TOKEN_KEY = 'documind_token';

let token = localStorage.getItem(TOKEN_KEY) || '';
let user = null;
let guest = false;
let selectedFile = null;
let currentResult = null;
let currentHistoryId = null;
let sourceUrl = null;
let viewVersion = 0;
let authMode = 'login';
let models = null;

const TYPE_LABELS = { invoice: 'Facture', receipt: 'Reçu', cheque: 'Chèque', contract: 'Contrat' };
const FIELD_LABELS = {
  TOTAL: 'Total', SUBTOTAL: 'Sous-total', TAX: 'Taxe / TVA', DATE: 'Date', TIME: 'Heure', NUMBER: 'Numéro', STORE: 'Magasin',
  ADDRESS: 'Adresse', PHONE: 'Téléphone', RECEIPT_NO: 'N° de ticket', PAYMENT: 'Paiement', BANK: 'Banque', CHEQUE_NO: 'N° de chèque',
  PAYEE: 'Bénéficiaire', AMOUNT: 'Montant', AMOUNT_WORDS: 'Montant en lettres', PLACE: 'Lieu', ACCOUNT_NO: 'N° de compte',
  MICR: 'Ligne MICR', SIGNATURE: 'Signature', CONTRACT_NO: 'N° de contrat', CONTRACT_DATE: 'Date du contrat', CONTRACT_TYPE: 'Type de contrat',
  LENDER: 'Prêteur', BORROWER: 'Emprunteur', BORROWER_ID: 'Pièce d’identité', BORROWER_ADDRESS: 'Adresse de l’emprunteur', RATE: 'Taux (%)',
  DURATION_MONTHS: 'Durée (mois)', MONTHLY_PAYMENT: 'Mensualité', FIRST_PAYMENT_DATE: '1re échéance', IBAN: 'IBAN', SIGNING_DATE: 'Date de signature',
  SIGNED_LENDER: 'Signé par le prêteur', SIGNED_BORROWER: 'Signé par l’emprunteur', STAMP: 'Cachet', TITLE: 'Titre', CURRENCY: 'Devise',
  AMOUNT_CHECK: 'Contrôle du montant', PAYMENT_CHECK: 'Contrôle de la mensualité', SELLER_ADDRESS: 'Adresse du vendeur', DUE_DATE: 'Échéance',
};
const HIDDEN_COLUMNS = new Set(['file', 'N_ITEMS', 'CHECKS', 'ITEMS']);

// ------------------------------------------------------------------ small helpers
function node(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}
function show(view) {
  for (const name of ['upload', 'progress', 'result']) $(name + '-view').classList.toggle('hidden', name !== view);
}
function fieldLabel(key) {
  const k = String(key);
  return FIELD_LABELS[k.toUpperCase()] || (k.replace(/_/g, ' ').toLowerCase().replace(/^./, c => c.toUpperCase()));
}
function format(value) {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'number') return new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 2 }).format(value);
  return String(value);
}
// The API answers in English: the messages a person can meet are shown in French (anything else is shown as received).
const FR_ERRORS = {
  'Please sign in': 'Veuillez vous connecter.',
  'Wrong email or password': 'E-mail ou mot de passe incorrect.',
  'Wrong password': 'Mot de passe incorrect.',
  'An account with this email already exists': 'Un compte existe déjà avec cet e-mail.',
  'Enter a name, a valid email and a password of at least 8 characters': 'Saisissez un nom, un e-mail valide et un mot de passe d’au moins 8 caractères.',
  'No image stored for this scan': 'Aucune image n’est conservée pour ce document.',
  'Not found': 'Introuvable.',
};
const FR_PATTERNS = [
  [/^The database \(PostgreSQL\) is not reachable/, 'La base de données PostgreSQL est injoignable. Vérifiez DATABASE_URL et que le serveur est démarré.'],
  [/(model is not installed|No model is installed)/, 'Le modèle nécessaire n’est pas installé. Entraînez-le d’abord : '],
  [/larger than (\d+) MB/, 'Le fichier dépasse $1 Mo.'],
  [/empty file/, 'Le fichier est vide.'],
];
function translate(message) {
  if (FR_ERRORS[message]) return FR_ERRORS[message];
  for (const [re, fr] of FR_PATTERNS) {
    if (re.test(message)) return fr.endsWith(': ') ? fr + message : message.replace(re, fr);
  }
  return message;
}
function errorText(detail) {
  if (typeof detail === 'string') return translate(detail);
  if (Array.isArray(detail)) return detail.map(d => d.msg || '').filter(Boolean).join(' · ') || 'La demande a été refusée.';
  return 'La demande a été refusée.';
}
class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
async function request(url, options = {}) {
  const headers = new Headers(options.headers || {});
  if (token) headers.set('Authorization', 'Bearer ' + token);
  let response;
  try {
    response = await fetch(url, { ...options, headers });
  } catch (e) {
    throw new ApiError(0, 'Le serveur est indisponible.');
  }
  if (!response.ok) {
    let message = 'Le serveur a renvoyé une erreur (' + response.status + ').';
    try { message = errorText((await response.json()).detail); } catch (e) { /* not JSON */ }
    if (response.status === 401 && token) onSessionExpired();
    throw new ApiError(response.status, message);
  }
  return response;
}
const api = async (url, options) => (await request(url, options)).json();

function downloadBlob(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csvCell(v) {
  const s = v === null || v === undefined ? '' : String(v);
  return /[",\n\r;]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}
function resultToCsv(result) {
  const columns = result.columns && result.columns.length ? result.columns : Object.keys(result.row || {});
  const row = result.row || {};
  return '\ufeff' + columns.map(csvCell).join(',') + '\n' + columns.map(c => csvCell(row[c])).join(',') + '\n';
}

// ------------------------------------------------------------------ account
function setAuthMode(mode) {
  authMode = mode;
  const register = mode === 'register';
  $('tab-login').setAttribute('aria-selected', String(!register));
  $('tab-register').setAttribute('aria-selected', String(register));
  $('auth-name').classList.toggle('hidden', !register);
  $('auth-name-label').classList.toggle('hidden', !register);
  $('auth-password').autocomplete = register ? 'new-password' : 'current-password';
  $('auth-hint').textContent = register ? 'Au moins 8 caractères pour le mot de passe.' : '';
  $('auth-submit').firstChild.textContent = register ? 'Créer le compte ' : 'Se connecter ';
  $('auth-error').classList.add('hidden');
}
function showAuth() { setAuthMode('login'); $('auth-overlay').classList.remove('hidden'); $('auth-email').focus(); }
function hideAuth() { $('auth-overlay').classList.add('hidden'); }
function renderUser() {
  const label = $('user-label');
  label.replaceChildren();
  if (user) {
    label.append(document.createTextNode(user.name), node('small', user.email));
    $('auth-toggle').textContent = 'Déconnexion';
  } else {
    label.append(document.createTextNode('Invité'), node('small', 'Rien n’est enregistré'));
    $('auth-toggle').textContent = 'Connexion';
  }
}
function setSession(data) {
  token = data.token; user = data.user; guest = false;
  localStorage.setItem(TOKEN_KEY, token);
  renderUser(); hideAuth(); reset();
}
function clearSession() {
  token = ''; user = null;
  localStorage.removeItem(TOKEN_KEY);
  renderUser();
}
function onSessionExpired() {
  clearSession(); guest = false; showAuth();
  $('auth-error').textContent = 'Votre session a expiré : reconnectez-vous.';
  $('auth-error').classList.remove('hidden');
}
async function logout() {
  try { await request('/auth/logout', { method: 'POST' }); } catch (e) { /* the token may already be gone */ }
  clearSession(); guest = false; reset(); showAuth();
}

$('tab-login').onclick = () => setAuthMode('login');
$('tab-register').onclick = () => setAuthMode('register');
$('auth-guest').onclick = () => { guest = true; clearSession(); hideAuth(); reset(); };
$('auth-toggle').onclick = () => { if (user) logout(); else showAuth(); };
$('auth-form').addEventListener('submit', async e => {
  e.preventDefault();
  const error = $('auth-error');
  error.classList.add('hidden');
  const body = { email: $('auth-email').value.trim(), password: $('auth-password').value };
  if (authMode === 'register') body.name = $('auth-name').value.trim();
  $('auth-submit').disabled = true;
  try {
    const data = await api(authMode === 'register' ? '/auth/register' : '/auth/login', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    $('auth-password').value = '';
    setSession(data);
  } catch (err) {
    error.textContent = err.message;
    error.classList.remove('hidden');
  } finally {
    $('auth-submit').disabled = false;
  }
});

// ------------------------------------------------------------------ upload
function setFile(file) {
  selectedFile = file;
  $('drop-title').textContent = file ? file.name : 'Déposez votre document ici';
  $('file-info').textContent = file ? `${(file.size / 1024 / 1024).toFixed(2)} Mo · prêt à être importé` : 'ou choisissez un fichier sur votre ordinateur';
  $('submit').disabled = !file;
  $('upload-error').classList.add('hidden');
}
function releaseSource() {
  if (sourceUrl) { URL.revokeObjectURL(sourceUrl); sourceUrl = null; }
}
function reset() {
  viewVersion++;
  currentResult = null; currentHistoryId = null;
  releaseSource();
  $('file').value = '';
  setFile(null);
  $('breadcrumb').textContent = 'Nouveau document';
  show('upload');
  refreshHistory();
}
function progressError(message) {
  document.querySelector('.spinner').classList.add('hidden');
  $('progress-error').textContent = message;
  $('progress-error').classList.remove('hidden');
  $('back-after-error').classList.remove('hidden');
}
function progressStart(name) {
  show('progress');
  $('breadcrumb').textContent = 'Traitement du document';
  $('progress-name').textContent = name;
  $('progress-message').textContent = 'Détection du type et lecture OCR en cours…';
  $('progress-error').classList.add('hidden');
  $('back-after-error').classList.add('hidden');
  document.querySelector('.spinner').classList.remove('hidden');
  for (const id of ['step-upload', 'step-analysis', 'step-export']) $(id).classList.remove('on');
  $('step-upload').classList.add('on');
  $('step-analysis').classList.add('on');
}

$('file').addEventListener('change', e => setFile(e.target.files[0] || null));
for (const event of ['dragenter', 'dragover']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.add('dragging'); });
for (const event of ['dragleave', 'drop']) $('dropzone').addEventListener(event, e => {
  e.preventDefault();
  $('dropzone').classList.remove('dragging');
  if (event === 'drop') setFile(e.dataTransfer.files[0] || null);
});
$('upload-form').addEventListener('submit', async e => {
  e.preventDefault();
  if (!selectedFile) return;
  const error = $('upload-error');
  error.classList.add('hidden');
  const maxMb = Number($('max-mb').textContent) || 20;
  if (selectedFile.size > maxMb * 1024 * 1024) {
    error.textContent = `Le fichier dépasse ${maxMb} Mo.`;
    error.classList.remove('hidden');
    return;
  }
  const version = ++viewVersion;
  const file = selectedFile;
  progressStart(file.name);
  const data = new FormData();
  data.append('file', file);
  try {
    const result = await api('/extract?doc_type=' + encodeURIComponent($('doc-type').value), { method: 'POST', body: data });
    if (version !== viewVersion) return;
    $('step-export').classList.add('on');
    releaseSource();
    sourceUrl = URL.createObjectURL(file);
    currentHistoryId = null;
    renderResult(result, { name: file.name, isPdf: /\.pdf$/i.test(file.name), url: sourceUrl });
    refreshHistory();
  } catch (err) {
    if (version === viewVersion) progressError(err.message);
  }
});
$('back-after-error').onclick = reset;
$('new-document').onclick = reset;
$('refresh-history').onclick = refreshHistory;

// ------------------------------------------------------------------ history
async function refreshHistory() {
  const box = $('history');
  if (!user) {
    box.replaceChildren(node('p', guest || !token ? 'Connectez-vous pour conserver l’historique de vos documents.' : 'Chargement…', 'muted'));
    return;
  }
  try {
    const items = await api('/history');
    box.replaceChildren();
    if (!items.length) { box.append(node('p', 'Aucun document pour le moment.', 'muted')); return; }
    for (const item of items) {
      const row = node('div', undefined, 'history-row');
      const b = node('button', undefined, 'history-item' + (item.id === currentHistoryId ? ' active' : ''));
      b.type = 'button';
      b.append(node('strong', item.file));
      const meta = node('small');
      meta.append(node('span', TYPE_LABELS[item.doc_type] || item.doc_type, 'type-badge'),
        node('span', new Date(item.created * 1000).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short' })));
      if (item.n_warnings) meta.append(node('span', ` · ${item.n_warnings} alerte${item.n_warnings > 1 ? 's' : ''}`));
      b.append(meta);
      b.onclick = () => openHistory(item.id);
      const del = node('button', '×', 'history-del');
      del.type = 'button';
      del.title = 'Supprimer';
      del.setAttribute('aria-label', 'Supprimer ' + item.file);
      del.onclick = async () => {
        if (!confirm(`Supprimer « ${item.file} » de l’historique ?`)) return;
        try { await request('/history/' + item.id, { method: 'DELETE' }); } catch (err) { alert(err.message); return; }
        if (currentHistoryId === item.id) reset(); else refreshHistory();
      };
      row.append(b, del);
      box.append(row);
    }
  } catch (e) {
    $('history').replaceChildren(node('p', 'Historique indisponible.', 'muted'));
  }
}
async function openHistory(id) {
  const version = ++viewVersion;
  currentHistoryId = id;
  releaseSource();
  progressStart('Chargement du résultat…');
  $('progress-message').textContent = 'Chargement du résultat…';
  try {
    const item = await api('/history/' + id);
    if (version !== viewVersion) return;
    let source = null;
    if (item.has_img) {
      try {
        const blob = await (await request('/scans/' + id + '/image')).blob();
        sourceUrl = URL.createObjectURL(blob);
        source = { name: item.file, isPdf: /pdf/i.test(blob.type) || /\.pdf$/i.test(item.file), url: sourceUrl };
      } catch (e) { /* the picture is optional */ }
    }
    if (version !== viewVersion) return;
    renderResult(item.result, source || { name: item.file, missing: true });
    refreshHistory();
  } catch (err) {
    if (version === viewVersion) progressError(err.message);
  }
}

// ------------------------------------------------------------------ result
function setTab(name) {
  for (const b of document.querySelectorAll('[data-tab]')) b.setAttribute('aria-selected', String(b.dataset.tab === name));
  for (const tab of ['fields', 'articles', 'alerts', 'json']) $('tab-' + tab).classList.toggle('hidden', tab !== name);
}
for (const b of document.querySelectorAll('[data-tab]')) b.onclick = () => setTab(b.dataset.tab);

function confidenceBadge(value) {
  const pct = Math.round(value * 100);
  return node('span', pct + ' %', 'conf ' + (value >= 0.85 ? 'hi' : value >= 0.6 ? 'mid' : 'lo'));
}
function fieldRows(result) {
  const byLabel = {};
  for (const f of result.fields || []) (byLabel[f.label] = byLabel[f.label] || []).push(f);
  const row = result.row || {};
  const columns = (result.columns && result.columns.length ? result.columns : Object.keys(row)).filter(c => !HIDDEN_COLUMNS.has(c));
  const known = new Set(columns);
  const extra = Object.keys(byLabel).filter(l => !known.has(l));
  return [...columns, ...extra].map(key => {
    const found = byLabel[key] || [];
    const text = row[key] !== undefined && row[key] !== '' ? row[key] : found.map(f => f.text).join(' | ');
    const confidence = found.length ? found.reduce((s, f) => s + (f.confidence || 0), 0) / found.length : null;
    return { key, text, confidence };
  });
}
function renderSource(result, source) {
  const preview = $('source-preview');
  preview.replaceChildren();
  const open = $('open-source');
  if (!source || source.missing) {
    open.classList.add('hidden');
    preview.append(node('p', 'L’image originale n’est pas conservée pour ce document.', 'muted'));
    return;
  }
  open.href = source.url; open.classList.remove('hidden');
  if (source.isPdf) {
    const frame = document.createElement('iframe');
    frame.src = source.url; frame.title = 'Aperçu du document original';
    preview.append(frame);
    return;
  }
  const wrap = node('div', undefined, 'source-wrap');
  const img = document.createElement('img');
  img.alt = 'Document original importé';
  wrap.append(img);
  img.onload = () => {
    const w = img.naturalWidth, h = img.naturalHeight;
    if (!w || !h) return;
    for (const f of result.fields || []) {
      if (!f.bbox || (f.page && f.page > 1)) continue;
      const [x0, y0, x1, y1] = f.bbox;
      const box = node('div', undefined, 'source-box');
      box.dataset.label = f.label;
      box.title = `${fieldLabel(f.label)} : ${f.text}`;
      Object.assign(box.style, { left: (x0 / w * 100) + '%', top: (y0 / h * 100) + '%', width: ((x1 - x0) / w * 100) + '%', height: ((y1 - y0) / h * 100) + '%' });
      wrap.append(box);
    }
  };
  img.src = source.url;
  preview.append(wrap);
}
function highlight(label, on) {
  for (const box of document.querySelectorAll('.source-box')) if (box.dataset.label === label) box.classList.toggle('hot', on);
}

function renderResult(result, source) {
  currentResult = result;
  show('result');
  $('breadcrumb').textContent = 'Résultat';
  $('result-title').textContent = result.file || (source && source.name) || 'Document';
  const typeLabel = TYPE_LABELS[result.doc_type] || result.doc_type || '—';
  $('document-id').textContent = result.doc_type_source === 'auto' ? `Type détecté automatiquement : ${typeLabel}` : `Type choisi : ${typeLabel}`;

  const warnings = result.warnings || [];
  const row = result.row || {};
  $('review-status').textContent = warnings.length ? 'À vérifier · alertes' : 'À vérifier';
  $('metric-type').textContent = typeLabel;
  $('metric-pages').textContent = (result.pages || []).length || 1;
  $('metric-lines').textContent = (result.items || []).length;
  const total = row.TOTAL || row.AMOUNT;
  $('metric-total-label').textContent = row.TOTAL ? 'TOTAL' : row.AMOUNT ? 'MONTANT' : 'TOTAL';
  $('metric-total').textContent = total ? `${total} ${row.CURRENCY || ''}`.trim() : 'Non extrait';

  $('download-json').onclick = e => { e.preventDefault(); downloadBlob((result.file || 'document') + '.json', JSON.stringify(result, null, 2), 'application/json'); };
  $('download-csv').onclick = e => { e.preventDefault(); downloadBlob(`${result.doc_type || 'document'}.csv`, resultToCsv(result), 'text/csv;charset=utf-8'); };

  const list = $('fields-list');
  list.replaceChildren();
  for (const { key, text, confidence } of fieldRows(result)) {
    const line = node('div');
    line.append(node('dt', fieldLabel(key)));
    const value = node('dd', format(text), text ? '' : 'missing');
    value.dir = 'auto';
    if (confidence !== null && text) value.append(confidenceBadge(confidence));
    line.append(value);
    line.onmouseenter = () => highlight(key, true);
    line.onmouseleave = () => highlight(key, false);
    list.append(line);
  }
  renderSource(result, source);

  const items = result.items || [];
  const table = $('articles-table');
  table.replaceChildren();
  if (items.length) {
    const keys = [...new Set(items.flatMap(it => Object.keys(it)))].filter(k => k !== 'bbox' && items.some(it => ['string', 'number'].includes(typeof it[k])));
    const thead = node('thead'), tr = node('tr');
    keys.forEach(k => tr.append(node('th', fieldLabel(k))));
    thead.append(tr); table.append(thead);
    const body = node('tbody');
    for (const item of items) {
      const r = node('tr');
      for (const k of keys) {
        const cell = node('td', format(item[k]), item[k] == null || item[k] === '' ? 'missing' : '');
        cell.dir = 'auto';
        r.append(cell);
      }
      body.append(r);
    }
    table.append(body);
  } else {
    table.append(node('caption', 'Aucune ligne structurée extraite pour ce type de document.'));
  }
  $('article-count').textContent = items.length;

  $('alert-count').textContent = warnings.length;
  const alerts = $('alerts-list');
  alerts.replaceChildren();
  for (const w of warnings.length ? warnings : [{ message: 'Aucune alerte enregistrée. Vérifiez les valeurs avec le document original.' }]) {
    alerts.append(node('li', (w.page ? `Page ${w.page} · ` : '') + (w.message || w.code || '')));
  }
  $('checks-note').textContent = row.CHECKS ? 'Contrôles : ' + row.CHECKS : '';
  $('json-output').textContent = JSON.stringify(result, null, 2);
  setTab('fields');
}
$('copy-json').onclick = async () => {
  try { await navigator.clipboard.writeText($('json-output').textContent); $('copy-json').textContent = 'Copié ✓'; }
  catch (e) { $('copy-json').textContent = 'Copie impossible'; }
  setTimeout(() => { $('copy-json').textContent = 'Copier le JSON'; }, 1500);
};

// ------------------------------------------------------------------ start
async function loadModels() {
  try {
    const health = await api('/health');
    models = health.models;
    const select = $('doc-type');
    let any = false;
    for (const opt of select.options) {
      if (opt.value === 'auto') continue;
      const ok = !!models[opt.value];
      opt.disabled = !ok;
      if (!ok && !opt.textContent.includes('(modèle absent)')) opt.textContent += ' (modèle absent)';
      any = any || ok;
    }
    const note = $('models-note');
    if (!any) {
      note.textContent = 'Aucun modèle n’est installé : entraînez-en un (voir le README) avant d’analyser un document.';
      note.classList.remove('hidden');
    }
    if (health.database === 'unreachable') {
      note.textContent = 'La base de données PostgreSQL est injoignable : la connexion et l’historique sont indisponibles.';
      note.classList.remove('hidden');
    }
  } catch (e) { /* the upload will report the problem */ }
}
(async () => {
  renderUser();
  loadModels();
  if (token) {
    try {
      user = await api('/auth/me');
      renderUser();
      reset();
      return;
    } catch (e) { clearSession(); }
  }
  reset();
  showAuth();
})();
