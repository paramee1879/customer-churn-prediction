let churnCount = 0;
let stayCount  = 0;
let predCount  = 0;

// ── Section Navigation ────────────────────────────────────────────────────────
function showSection(name) {
  ['predict','models','about'].forEach(s => {
    const el = document.getElementById('section-' + s);
    if (el) el.style.display = 'none';
  });
  const target = document.getElementById('section-' + name);
  if (target) target.style.display = '';
  document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.pill').forEach(p => {
    if (p.textContent.trim().toLowerCase() === name) p.classList.add('active');
  });
}

// ── Prediction ────────────────────────────────────────────────────────────────
async function predict() {
  const btn = document.querySelector('.predict-btn');
  btn.classList.add('loading');
  btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg> Predicting...';

  const payload = {
    model:            document.getElementById('modelSelect').value,
    gender:           document.getElementById('gender').value,
    SeniorCitizen:    document.getElementById('SeniorCitizen').value,
    Partner:          document.getElementById('Partner').value,
    Dependents:       document.getElementById('Dependents').value,
    tenure:           document.getElementById('tenure').value,
    PhoneService:     document.getElementById('PhoneService').value,
    MultipleLines:    document.getElementById('MultipleLines').value,
    InternetService:  document.getElementById('InternetService').value,
    OnlineSecurity:   document.getElementById('OnlineSecurity').value,
    TechSupport:      document.getElementById('TechSupport').value,
    Contract:         document.getElementById('Contract').value,
    PaperlessBilling: document.getElementById('PaperlessBilling').value,
    PaymentMethod:    document.getElementById('PaymentMethod').value,
    MonthlyCharges:   document.getElementById('MonthlyCharges').value,
    TotalCharges:     document.getElementById('TotalCharges').value,
  };

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    showResult(data, payload);
    addHistory(data, payload);
  } catch (e) {
    alert('Could not connect to server. Make sure Flask is running.');
  } finally {
    btn.classList.remove('loading');
    btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg> Predict Churn';
  }
}

// ── Display Result ────────────────────────────────────────────────────────────
function showResult(data, payload) {
  document.getElementById('resultPlaceholder').style.display = 'none';
  document.getElementById('resultContent').style.display     = '';

  const isChurn = data.prediction === 1;

  // Verdict
  document.getElementById('verdictIcon').textContent  = isChurn ? '⚠️' : '✅';
  const lbl = document.getElementById('verdictLabel');
  lbl.textContent = data.label;
  lbl.className   = 'verdict-label ' + (isChurn ? 'churn' : 'stay');
  document.getElementById('verdictModel').textContent = 'Model: ' + data.model_used;

  // Probabilities
  document.getElementById('churnProb').textContent = data.churn_prob + '%';
  document.getElementById('stayProb').textContent  = data.stay_prob  + '%';

  // Gauge arc (total arc length ≈ 251)
  const arcLen = Math.round((data.churn_prob / 100) * 251);
  const arc = document.getElementById('gaugeArc');
  arc.setAttribute('stroke-dasharray', arcLen + ' 251');
  document.getElementById('gaugeText').textContent = data.churn_prob + '%';

  // Risk badge
  const badge = document.getElementById('riskBadge');
  badge.textContent = data.risk_level;
  badge.className   = 'risk-badge ' + data.risk_level;

  // Factors
  const list = document.getElementById('factorsList');
  list.innerHTML = data.factors.map(f => `<li>${f}</li>`).join('');
}

// ── History Table ─────────────────────────────────────────────────────────────
function addHistory(data, payload) {
  predCount++;
  if (data.prediction === 1) churnCount++; else stayCount++;
  document.getElementById('churnCount').textContent = churnCount;
  document.getElementById('stayCount').textContent  = stayCount;

  const tbody = document.getElementById('historyBody');
  const empty = tbody.querySelector('.empty-row');
  if (empty) empty.remove();

  const isChurn = data.prediction === 1;
  const tr = document.createElement('tr');
  tr.innerHTML = `
    <td>${predCount}</td>
    <td>${payload.Contract}</td>
    <td>${payload.tenure} mo</td>
    <td>$${payload.MonthlyCharges}</td>
    <td>${payload.InternetService}</td>
    <td style="font-size:11px;color:#9ca3af">${data.model_used}</td>
    <td><strong style="color:${isChurn ? '#ef4444' : '#22c55e'}">${data.churn_prob}%</strong></td>
    <td><span class="tag ${isChurn ? 'churn' : 'stay'}">${data.label}</span></td>
  `;
  tbody.insertBefore(tr, tbody.firstChild);
}

function clearHistory() {
  churnCount = stayCount = predCount = 0;
  document.getElementById('churnCount').textContent = 0;
  document.getElementById('stayCount').textContent  = 0;
  document.getElementById('historyBody').innerHTML =
    '<tr class="empty-row"><td colspan="8">No predictions yet.</td></tr>';
}
