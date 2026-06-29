import { useState } from "react";
import "./App.css";

// ─────────────────────────────────────────────
// MODELO: Regresión Lineal Múltiple
// Entrenado sobre Financial Credit Dataset (981 registros)
// R² = 0.960 | MAE = 7.94 miles USD
// ISWZ3401 — Granda · Gavilánes · López
// ─────────────────────────────────────────────
const MODEL = {
  intercept: 104.94377510040162,
  coef: {
    Gender: 0.19044698705994764,
    Married: -0.0043680693223926426,
    Dependents: 0.731043238994454,
    Education: -0.12647538906532854,
    Self_Employed: 1.0239309239654641,
    ApplicantIncome: 4.909929393905505,
    CoapplicantIncome: 2.2475623623747407,
    Loan_Amount_Term: 1.4808326032938723,
    Credit_History: -0.026231070653993455,
    Property_Area: -2.2395820537432667,
    CreditScore: 2.6240982244809685,
    PropertyValue: 73.01710181047548,
    DownPayment: -20.434092675280613,
    DebtToIncome: -2.883580017894868,
    InterestRate: -1.9760701901921223,
  },
  mean: {
    Gender: 0.8152610441767069,
    Married: 0.6358768406961178,
    Dependents: 0.7804551539491299,
    Education: 0.2289156626506024,
    Self_Employed: 0.11780455153949129,
    ApplicantIncome: 5300.785809906291,
    CoapplicantIncome: 1655.5741900785006,
    Loan_Amount_Term: 340.8460508701473,
    Credit_History: 0.8433734939759037,
    Property_Area: 1.0655957161981258,
    CreditScore: 664.4578313253012,
    PropertyValue: 332.6041499330656,
    DownPayment: 183.63400267737615,
    DebtToIncome: 0.3408393574297188,
    InterestRate: 11.360896921017403,
  },
  std: {
    Gender: 0.38808565294869185,
    Married: 0.481183420498298,
    Dependents: 1.0270730466571278,
    Education: 0.42013483793163126,
    Self_Employed: 0.32237654873776195,
    ApplicantIncome: 5942.761086872726,
    CoapplicantIncome: 2982.0852517149497,
    Loan_Amount_Term: 65.86995113847713,
    Credit_History: 0.36344826816863507,
    Property_Area: 0.7980781885600413,
    CreditScore: 119.69699262061128,
    PropertyValue: 191.1767007766891,
    DownPayment: 109.42394726956957,
    DebtToIncome: 0.17795982249996475,
    InterestRate: 2.238093141281979,
  },
};

const FEAT_LABELS = {
  PropertyValue: "Valor propiedad",
  DownPayment: "Cuota inicial",
  ApplicantIncome: "Ingreso solicitante",
  CoapplicantIncome: "Ingreso co-solicitante",
  CreditScore: "Score crediticio",
  DebtToIncome: "Ratio deuda/ingreso",
  InterestRate: "Tasa de interés",
  Property_Area: "Zona geográfica",
  Loan_Amount_Term: "Plazo del préstamo",
  Self_Employed: "Trabajo independiente",
  Dependents: "Dependientes",
  Credit_History: "Historial crediticio",
  Education: "Nivel educativo",
  Married: "Estado civil",
  Gender: "Género",
};

const FEAT_DESCRIPTIONS = {
  PropertyValue: "Valor de mercado de la propiedad (miles USD)",
  DownPayment: "Pago inicial aportado por el solicitante (miles USD)",
  ApplicantIncome: "Ingreso mensual bruto del solicitante (USD)",
  CoapplicantIncome: "Ingreso mensual bruto del co-solicitante (USD)",
  CreditScore: "Puntuación FICO — escala 300–850",
  DebtToIncome: "Deuda mensual actual / Ingreso mensual total",
  InterestRate: "Tasa de interés anual pactada (%)",
  Property_Area: "Zona: 0 = Rural, 1 = Semiurbana, 2 = Urbana",
  Loan_Amount_Term: "Plazo total del crédito en días",
  Self_Employed: "Modalidad laboral: 0 = Empleado formal, 1 = Independiente",
  Dependents: "Número de personas que dependen económicamente del solicitante",
  Credit_History: "0 = Con morosidad reportada, 1 = Sin morosidad",
  Education: "0 = Título universitario, 1 = Sin título universitario",
  Married: "0 = Soltero/a, 1 = Casado/a o en unión",
  Gender: "0 = Femenino, 1 = Masculino",
};

// ─────────────────────────────────────────────
// PREDICCIÓN — StandardScaler + Regresión Lineal
// ─────────────────────────────────────────────
function predict(raw) {
  let prediction = MODEL.intercept;
  const contributions = {};
  const zscores = {};
  for (const feat of Object.keys(MODEL.coef)) {
    const z = (raw[feat] - MODEL.mean[feat]) / MODEL.std[feat];
    const contrib = MODEL.coef[feat] * z;
    zscores[feat] = z;
    contributions[feat] = contrib;
    prediction += contrib;
  }
  return {
    amount: Math.max(10, Math.round(prediction * 10) / 10),
    contributions,
    zscores,
  };
}

function generateExplanation(raw, amount, contributions) {
  const ltv = amount / raw.PropertyValue;
  const riskLevel = ltv < 0.7 ? "bajo" : ltv < 0.85 ? "moderado" : "elevado";
  const sorted = Object.entries(contributions)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 3);
  const factorDesc = sorted.map(([feat, val]) => {
    const label = FEAT_LABELS[feat];
    const dir = val > 0 ? "incrementa" : "reduce";
    return `${label} ${dir} el monto en ${Math.abs(val).toFixed(1)}k USD`;
  });
  const zones = { 0: "rural", 1: "semiurbana", 2: "urbana" };
  const zone = zones[raw.Property_Area] ?? "urbana";
  return `Se recomienda aprobar ${amount.toFixed(1)} miles USD para este solicitante en zona ${zone}, con propiedad valorada en ${raw.PropertyValue}k USD y cuota inicial de ${raw.DownPayment}k USD (LTV: ${(ltv * 100).toFixed(1)}%, riesgo ${riskLevel}). Los tres factores más influyentes son: ${factorDesc[0]}, ${factorDesc[1]}, y ${factorDesc[2]}. El modelo de Regresión Lineal Múltiple (R²=0.960) evalúa que el perfil financiero del solicitante es ${raw.CreditScore >= 680 ? "sólido" : "aceptable"} para esta operación crediticia.`;
}

// ─────────────────────────────────────────────
// FUNCIONES DE RATING DE RIESGO
// ─────────────────────────────────────────────
function creditScoreBand(score) {
  if (score >= 800) return { label: "Excepcional", cls: "rb-success", desc: "800–850 · Máxima confiabilidad crediticia" };
  if (score >= 740) return { label: "Muy bueno", cls: "rb-success", desc: "740–799 · Muy bajo riesgo de incumplimiento" };
  if (score >= 670) return { label: "Bueno", cls: "rb-info", desc: "670–739 · Perfil crediticio estándar" };
  if (score >= 580) return { label: "Regular", cls: "rb-warning", desc: "580–669 · Riesgo moderado-alto" };
  return { label: "Deficiente", cls: "rb-danger", desc: "< 580 · Alto riesgo de incumplimiento" };
}

function dtiRating(dti) {
  if (dti <= 0.20) return { label: "Óptimo", cls: "rb-success", desc: "≤ 20% · Excelente capacidad de pago" };
  if (dti <= 0.28) return { label: "Aceptable", cls: "rb-success", desc: "21–28% · Dentro del estándar bancario" };
  if (dti <= 0.36) return { label: "Moderado", cls: "rb-warning", desc: "29–36% · En el límite recomendado" };
  if (dti <= 0.43) return { label: "Elevado", cls: "rb-warning", desc: "37–43% · Puede comprometer la aprobación" };
  return { label: "Crítico", cls: "rb-danger", desc: "> 43% · Supera los límites aceptables" };
}

function ltvRating(ltv) {
  if (ltv <= 0.60) return { label: "Conservador", cls: "rb-success", desc: "≤ 60% · Excelente cobertura patrimonial" };
  if (ltv <= 0.75) return { label: "Estándar", cls: "rb-info", desc: "61–75% · Dentro del estándar bancario" };
  if (ltv <= 0.85) return { label: "Elevado", cls: "rb-warning", desc: "76–85% · Requiere análisis adicional" };
  return { label: "Crítico", cls: "rb-danger", desc: "> 85% · Supera el umbral máximo recomendado" };
}

function liRating(li) {
  if (li <= 3) return { label: "Aceptable", cls: "rb-success" };
  if (li <= 5) return { label: "Moderado", cls: "rb-warning" };
  return { label: "Elevado", cls: "rb-danger" };
}

function fmtInput(feat, val) {
  const v = parseFloat(val);
  switch (feat) {
    case "ApplicantIncome": return `$${v.toLocaleString()}`;
    case "CoapplicantIncome": return `$${v.toLocaleString()}`;
    case "PropertyValue": return `${v.toFixed(0)}k`;
    case "DownPayment": return `${v.toFixed(0)}k`;
    case "CreditScore": return `${Math.round(v)}`;
    case "DebtToIncome": return `${(v * 100).toFixed(1)}%`;
    case "InterestRate": return `${v.toFixed(1)}%`;
    case "Loan_Amount_Term": return `${Math.round(v)} días`;
    case "Gender": return v === 1 ? "Masc. (1)" : "Fem. (0)";
    case "Married": return v === 1 ? "Casado (1)" : "Soltero (0)";
    case "Education": return v === 0 ? "Univ. (0)" : "Sin título (1)";
    case "Self_Employed": return v === 0 ? "Empleado (0)" : "Independ. (1)";
    case "Credit_History": return v === 1 ? "Sin mora (1)" : "Con ant. (0)";
    case "Property_Area": return ["Rural (0)", "Semiurb. (1)", "Urbana (2)"][Math.round(v)] ?? `${v}`;
    case "Dependents": return `${Math.round(v)}`;
    default: return v.toFixed(3);
  }
}

// ─────────────────────────────────────────────
// COMPONENTE PRINCIPAL
// ─────────────────────────────────────────────
export default function App() {
  const [activeTab, setActiveTab] = useState("solicitud");
  const [form, setForm] = useState({
    PropertyValue: 280,
    DownPayment: 80,
    ApplicantIncome: 5000,
    CoapplicantIncome: 2000,
    CreditScore: 700,
    DebtToIncome: 0.28,
    InterestRate: 10.5,
    Gender: 1,
    Married: 1,
    Dependents: 0,
    Education: 0,
    Self_Employed: 0,
    Property_Area: 2,
    Loan_Amount_Term: 360,
    Credit_History: 1,
  });
  const [result, setResult] = useState(null);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setForm((prev) => ({ ...prev, [name]: parseFloat(value) }));
  };

  const handlePredict = () => {
    const { amount, contributions, zscores } = predict(form);
    const ltv = amount / form.PropertyValue;
    const totalIncome = form.ApplicantIncome + form.CoapplicantIncome;
    const loanToIncome = (amount * 1000) / totalIncome;
    const risk =
      ltv < 0.7
        ? { label: "Bajo riesgo", cls: "badge-success" }
        : ltv < 0.85
        ? { label: "Riesgo moderado", cls: "badge-warning" }
        : { label: "Alto riesgo", cls: "badge-danger" };

    const allFactors = Object.entries(contributions).sort(
      (a, b) => Math.abs(b[1]) - Math.abs(a[1])
    );
    const topFactors = allFactors.slice(0, 6);
    const explanation = generateExplanation(form, amount, contributions);

    setResult({ amount, contributions, zscores, allFactors, topFactors, explanation, risk, ltv, loanToIncome });

    if (activeTab === "solicitud") {
      setTimeout(() => {
        document.getElementById("result-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 100);
    }
  };

  return (
    <div className="app">
      {/* HEADER */}
      <header className="header">
        <div className="header-inner">
          <div className="header-brand">
            <div className="header-logo">🏦</div>
            <div>
              <div className="header-company">Dream Housing Finance Company</div>
              <h1 className="header-title">Simulador de Crédito Hipotecario</h1>
              <p className="header-sub">Módulo de Evaluación Crediticia Automatizada · ISWZ3401</p>
            </div>
          </div>
          <div className="header-meta">
            <div className="header-stat">
              <span className="stat-val">0.960</span>
              <span className="stat-lbl">R² Score</span>
            </div>
            <div className="header-stat">
              <span className="stat-val">981</span>
              <span className="stat-lbl">Registros</span>
            </div>
            <div className="header-stat">
              <span className="stat-val">15</span>
              <span className="stat-lbl">Variables</span>
            </div>
            <div className="header-stat">
              <span className="stat-val">±7.9k</span>
              <span className="stat-lbl">MAE (USD)</span>
            </div>
          </div>
        </div>
      </header>

      {/* TABS */}
      <nav className="tabs-bar">
        <div className="tabs-inner">
          <button
            className={`tab-btn${activeTab === "solicitud" ? " tab-active" : ""}`}
            onClick={() => setActiveTab("solicitud")}
          >
            📋 Solicitud de Crédito
          </button>
          <button
            className={`tab-btn${activeTab === "analista" ? " tab-active" : ""}`}
            onClick={() => setActiveTab("analista")}
          >
            🔬 Panel del Analista
          </button>
        </div>
      </nav>

      {/* CONTENIDO */}
      <div className="content">
        {activeTab === "solicitud" && (
          <>
            {/* FORMULARIO */}
            <div className="card">
              <div className="section-title">Información financiera</div>
              <div className="grid-2">
                <Field label="Valor de la propiedad (miles USD)">
                  <input type="number" name="PropertyValue" value={form.PropertyValue} onChange={handleChange} min={50} max={1200} step={5} />
                </Field>
                <Field label="Cuota inicial (miles USD)">
                  <input type="number" name="DownPayment" value={form.DownPayment} onChange={handleChange} min={10} max={500} step={5} />
                </Field>
                <Field label="Ingreso solicitante (USD/mes)">
                  <input type="number" name="ApplicantIncome" value={form.ApplicantIncome} onChange={handleChange} min={150} max={81000} step={100} />
                </Field>
                <Field label="Ingreso co-solicitante (USD/mes)">
                  <input type="number" name="CoapplicantIncome" value={form.CoapplicantIncome} onChange={handleChange} min={0} max={41000} step={100} />
                </Field>
                <Field label="Score crediticio (300–850)">
                  <input type="number" name="CreditScore" value={form.CreditScore} onChange={handleChange} min={300} max={850} />
                </Field>
                <Field label="Ratio deuda / ingreso (DTI)">
                  <input type="number" name="DebtToIncome" value={form.DebtToIncome} onChange={handleChange} min={0.05} max={0.75} step={0.01} />
                </Field>
                <Field label="Tasa de interés anual (%)">
                  <input type="number" name="InterestRate" value={form.InterestRate} onChange={handleChange} min={6.5} max={18} step={0.1} />
                </Field>
                <Field label="Plazo del préstamo">
                  <select name="Loan_Amount_Term" value={form.Loan_Amount_Term} onChange={handleChange}>
                    <option value={180}>180 días (6 meses)</option>
                    <option value={240}>240 días (8 meses)</option>
                    <option value={300}>300 días (10 meses)</option>
                    <option value={360}>360 días (12 meses)</option>
                    <option value={480}>480 días (16 meses)</option>
                  </select>
                </Field>
              </div>

              <div className="section-title" style={{ marginTop: "1.5rem" }}>Información del solicitante</div>
              <div className="grid-3">
                <Field label="Género">
                  <select name="Gender" value={form.Gender} onChange={handleChange}>
                    <option value={1}>Masculino</option>
                    <option value={0}>Femenino</option>
                  </select>
                </Field>
                <Field label="Estado civil">
                  <select name="Married" value={form.Married} onChange={handleChange}>
                    <option value={1}>Casado/a</option>
                    <option value={0}>Soltero/a</option>
                  </select>
                </Field>
                <Field label="Dependientes">
                  <select name="Dependents" value={form.Dependents} onChange={handleChange}>
                    <option value={0}>0</option>
                    <option value={1}>1</option>
                    <option value={2}>2</option>
                    <option value={3}>3+</option>
                  </select>
                </Field>
                <Field label="Nivel educativo">
                  <select name="Education" value={form.Education} onChange={handleChange}>
                    <option value={0}>Universitario</option>
                    <option value={1}>Sin título</option>
                  </select>
                </Field>
                <Field label="Situación laboral">
                  <select name="Self_Employed" value={form.Self_Employed} onChange={handleChange}>
                    <option value={0}>Empleado formal</option>
                    <option value={1}>Independiente</option>
                  </select>
                </Field>
                <Field label="Zona de la propiedad">
                  <select name="Property_Area" value={form.Property_Area} onChange={handleChange}>
                    <option value={2}>Urbana</option>
                    <option value={1}>Semiurbana</option>
                    <option value={0}>Rural</option>
                  </select>
                </Field>
                <Field label="Historial crediticio">
                  <select name="Credit_History" value={form.Credit_History} onChange={handleChange}>
                    <option value={1}>Bueno (sin morosidad)</option>
                    <option value={0}>Con antecedentes</option>
                  </select>
                </Field>
              </div>

              <button className="btn-predict" onClick={handlePredict}>
                Calcular monto recomendado
              </button>
            </div>

            {/* RESULTADO */}
            {result && (
              <div className="card result-card" id="result-section">
                <div className="result-header">
                  <div>
                    <div className="result-label">Monto de crédito recomendado</div>
                    <div className="result-amount">
                      {result.amount.toFixed(1)}
                      <span className="result-unit"> miles USD</span>
                    </div>
                  </div>
                  <span className={`badge ${result.risk.cls}`}>{result.risk.label}</span>
                </div>

                <div className="metrics-row">
                  <MetricCard label="R² del modelo" value="0.960" />
                  <MetricCard label="Error medio (MAE)" value="±7.94k USD" />
                  <MetricCard label="LTV ratio" value={`${(result.ltv * 100).toFixed(1)}%`} />
                  <MetricCard label="Algoritmo" value="Reg. Lineal" small />
                </div>

                <div className="section-title" style={{ marginTop: "1.25rem" }}>
                  Factores con mayor impacto en la predicción
                </div>
                <div className="coef-list">
                  {result.topFactors.map(([feat, val]) => {
                    const maxAbs = Math.max(...result.topFactors.map(([, v]) => Math.abs(v)));
                    const pct = Math.round((Math.abs(val) / maxAbs) * 100);
                    const pos = val >= 0;
                    return (
                      <div className="coef-row" key={feat}>
                        <span className="coef-name">{FEAT_LABELS[feat] || feat}</span>
                        <div className="coef-track">
                          <div className={`coef-fill ${pos ? "pos" : "neg"}`} style={{ width: `${pct}%` }} />
                        </div>
                        <span className={`coef-val ${pos ? "pos" : "neg"}`}>
                          {pos ? "+" : ""}{val.toFixed(1)}k
                        </span>
                      </div>
                    );
                  })}
                </div>

                <div className="ai-box">
                  <div className="ai-label">Análisis del sistema</div>
                  <p className="ai-text">{result.explanation}</p>
                </div>

                <div className="model-footer">
                  <span>Modelo entrenado con <strong>981 registros · 15 variables</strong></span>
                  <span>Financial Credit Dataset · Dream Housing Finance Co.</span>
                  <span><strong>ISWZ3401</strong> — Granda · Gavilánes · López</span>
                </div>
              </div>
            )}
          </>
        )}

        {activeTab === "analista" && (
          <AnalystPanel result={result} form={form} onCalculate={handlePredict} />
        )}
      </div>

      <footer className="footer">
        <div className="footer-inner">
          <span><strong>Dream Housing Finance Company</strong></span>
          <span>ISWZ3401 · Granda · Gavilánes · López</span>
          <span>Regresión Lineal Múltiple · R² = 0.960 · MAE = ±7.94k USD · Dataset: 981 registros</span>
        </div>
      </footer>
    </div>
  );
}

// ─────────────────────────────────────────────
// PANEL DEL ANALISTA
// ─────────────────────────────────────────────
function AnalystPanel({ result, form, onCalculate }) {
  if (!result) {
    return (
      <div className="card analyst-empty">
        <div className="analyst-empty-icon">🔬</div>
        <h3>Sin predicción activa</h3>
        <p>
          Ve a <strong>Solicitud de Crédito</strong>, completa el formulario y ejecuta el cálculo.
          El análisis técnico detallado aparecerá aquí.
        </p>
        <button className="btn-predict" style={{ maxWidth: 280, margin: "1.5rem auto 0" }} onClick={onCalculate}>
          Calcular con valores actuales
        </button>
      </div>
    );
  }

  const totalIncome = form.ApplicantIncome + form.CoapplicantIncome;
  const totalContrib = result.allFactors.reduce((s, [, v]) => s + Math.abs(v), 0);
  const totalCoefAbs = Object.values(MODEL.coef).reduce((s, v) => s + Math.abs(v), 0);

  const csBand = creditScoreBand(form.CreditScore);
  const dtiR = dtiRating(form.DebtToIncome);
  const ltvR = ltvRating(result.ltv);
  const liR = liRating(result.loanToIncome);

  return (
    <>
      {/* 1. RESUMEN DEL MODELO */}
      <div className="card">
        <div className="section-title">Resumen del Modelo Predictivo</div>

        <div className="model-overview-grid">
          <ModelStat label="Algoritmo" value="Reg. Lineal Múltiple" note="Supervisado · Variable continua" />
          <ModelStat label="R² — Coef. de Determinación" value="0.9600" note="96.0% de la varianza explicada" accent />
          <ModelStat label="MAE — Error Absoluto Medio" value="7.94k USD" note="Desviación promedio del modelo" />
          <ModelStat label="Dataset de entrenamiento" value="981 registros" note="Financial Credit Dataset" />
          <ModelStat label="Variables predictoras" value="15 features" note="Cuantitativas y categóricas (OHE)" />
          <ModelStat label="Intercepto (β₀)" value="104.944" note="Monto base antes de ajuste" />
        </div>

        <div className="model-formula">
          <div className="formula-label">Ecuación del modelo — StandardScaler + OLS</div>
          <div className="formula-text">
            <span className="formula-em">LoanAmount</span>
            {" = 104.944 + Σ [ βᵢ × (xᵢ − μᵢ) / σᵢ ]  para i = 1…15"}
          </div>
          <div className="formula-note">
            μᵢ = media de entrenamiento · σᵢ = desviación estándar de entrenamiento ·
            βᵢ = coeficiente OLS ajustado
          </div>
        </div>

        <div className="model-interpret">
          <div className="interpret-title">Interpretación del R² = 0.960</div>
          <p>
            El modelo explica el <strong>96.0%</strong> de la varianza en los montos de crédito del
            dataset de entrenamiento (n = 981). Este nivel de ajuste es considerado <strong>excelente</strong>{" "}
            para regresión lineal en finanzas crediticias. El <strong>4% restante</strong> corresponde a
            variabilidad no capturada por las 15 variables incluidas (factores cualitativos, condiciones
            macroeconómicas, políticas internas, etc.). El MAE de ±7.94k USD indica que, en promedio, la
            predicción se desvía menos de 8 mil dólares del monto real aprobado en datos históricos.
          </p>
        </div>
      </div>

      {/* 2. TABLA COMPLETA DE VARIABLES */}
      <div className="card">
        <div className="section-title">Análisis Completo de Variables — Predicción Actual</div>
        <p className="table-intro">
          Contribución de cada variable al monto predicho de{" "}
          <strong>{result.amount.toFixed(1)}k USD</strong>, ordenadas por impacto absoluto.
          El Z-score indica cuántas desviaciones estándar se aleja el valor ingresado de la media del dataset.
        </p>

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th style={{ minWidth: 160 }}>Variable</th>
                <th>Valor ingresado</th>
                <th>Media μ</th>
                <th>Desv. Est. σ</th>
                <th>Z-score</th>
                <th>Coef. β</th>
                <th style={{ minWidth: 130 }}>Contribución</th>
                <th>Import. %</th>
              </tr>
            </thead>
            <tbody>
              {result.allFactors.map(([feat, contrib]) => {
                const z = result.zscores[feat];
                const pct = totalContrib > 0 ? Math.round((Math.abs(contrib) / totalContrib) * 100) : 0;
                const pos = contrib >= 0;
                return (
                  <tr key={feat}>
                    <td>
                      <div className="feat-name">{FEAT_LABELS[feat]}</div>
                      <div className="feat-desc">{FEAT_DESCRIPTIONS[feat]}</div>
                    </td>
                    <td className="num">{fmtInput(feat, form[feat])}</td>
                    <td className="num muted">{MODEL.mean[feat].toFixed(3)}</td>
                    <td className="num muted">{MODEL.std[feat].toFixed(3)}</td>
                    <td className={`num ${z > 0 ? "pos" : z < 0 ? "neg" : ""}`}>{z.toFixed(3)}</td>
                    <td className="num muted">{MODEL.coef[feat] >= 0 ? "+" : ""}{MODEL.coef[feat].toFixed(4)}</td>
                    <td>
                      <div className="contrib-cell">
                        <span className={`contrib-val ${pos ? "pos" : "neg"}`}>
                          {pos ? "+" : ""}{contrib.toFixed(2)}k
                        </span>
                        <div className="contrib-bar-track">
                          <div className={`contrib-bar-fill ${pos ? "pos" : "neg"}`} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    </td>
                    <td>
                      <span className="importance-pct">{pct}%</span>
                    </td>
                  </tr>
                );
              })}
              <tr className="total-row">
                <td colSpan={6}><strong>Intercepto β₀ + Suma de contribuciones</strong></td>
                <td className="num"><strong>≈ {result.amount.toFixed(1)}k USD</strong></td>
                <td><strong>100%</strong></td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* DESGLOSE MATEMÁTICO */}
        <div className="math-breakdown">
          <div className="math-title">Desglose matemático de la predicción</div>
          <div className="math-line">Intercepto (β₀) = +{MODEL.intercept.toFixed(3)}k</div>
          {result.allFactors.slice(0, 6).map(([feat, contrib]) => (
            <div className="math-line" key={feat}>
              {FEAT_LABELS[feat]}: {MODEL.coef[feat] >= 0 ? "+" : ""}{MODEL.coef[feat].toFixed(4)} × {result.zscores[feat].toFixed(4)} = {contrib >= 0 ? "+" : ""}{contrib.toFixed(3)}k
            </div>
          ))}
          {result.allFactors.length > 6 && (
            <div className="math-line muted">+ {result.allFactors.length - 6} variables más…</div>
          )}
          <div className="math-line total">
            Total = {result.amount.toFixed(1)}k USD
          </div>
        </div>
      </div>

      {/* 3. DIAGNÓSTICO DE RIESGO */}
      <div className="card">
        <div className="section-title">Diagnóstico de Riesgo Crediticio</div>

        <div className="risk-grid">
          <RiskCard
            label="Ratio LTV"
            value={`${(result.ltv * 100).toFixed(1)}%`}
            rating={ltvR}
            formula="LTV = Crédito / Valor propiedad"
            detail={`${result.amount.toFixed(1)}k / ${form.PropertyValue}k USD`}
          />
          <RiskCard
            label="Ratio DTI"
            value={`${(form.DebtToIncome * 100).toFixed(1)}%`}
            rating={dtiR}
            formula="DTI = Deuda mensual / Ingreso mensual"
            detail="Valor ingresado directamente"
          />
          <RiskCard
            label="Score crediticio"
            value={form.CreditScore}
            rating={csBand}
            formula="Escala FICO: 300–850 puntos"
            detail={csBand.desc}
          />
          <RiskCard
            label="Ratio L/I (Préstamo / Ingreso)"
            value={`${result.loanToIncome.toFixed(2)}×`}
            rating={liR}
            formula="L/I = (Monto×1000) / Ingreso total"
            detail={`${(result.amount * 1000).toFixed(0)} / ${totalIncome.toFixed(0)} USD`}
          />
        </div>

        <div className="risk-matrix">
          <div className="risk-matrix-title">Matriz de factores cualitativos</div>
          {[
            ["Historial crediticio", form.Credit_History === 1
              ? <span className="text-success">✓ Sin morosidad reportada</span>
              : <span className="text-danger">✗ Con antecedentes de mora</span>],
            ["Zona geográfica", ["Rural", "Semiurbana", "Urbana"][form.Property_Area]],
            ["Situación laboral", form.Self_Employed === 0 ? "Empleado formal" : <span className="text-warn">Trabajador independiente</span>],
            ["Estado civil", form.Married === 1 ? "Casado/a o en unión" : "Soltero/a"],
            ["Nivel educativo", form.Education === 0 ? "Título universitario" : <span className="text-warn">Sin título universitario</span>],
            ["Dependientes económicos", `${form.Dependents === 3 ? "3 o más" : form.Dependents} persona(s)`],
            ["Ingreso combinado mensual", `$${totalIncome.toLocaleString()} USD`],
            ["Cuota inicial / Valor propiedad", `${((form.DownPayment / form.PropertyValue) * 100).toFixed(1)}% (${form.DownPayment}k / ${form.PropertyValue}k)`],
          ].map(([label, value]) => (
            <div className="risk-matrix-row" key={label}>
              <span>{label}</span>
              <span>{value}</span>
            </div>
          ))}
        </div>
      </div>

      {/* 4. PARÁMETROS DEL MODELO */}
      <div className="card">
        <div className="section-title">Parámetros Completos del Modelo — StandardScaler + OLS</div>
        <p className="table-intro">
          Parámetros de entrenamiento almacenados. La importancia relativa* se calcula como
          |β| / Σ|β| × 100. Los coeficientes positivos incrementan el monto recomendado;
          los negativos lo reducen, por unidad de desviación estándar.
        </p>

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th style={{ minWidth: 160 }}>Variable</th>
                <th>Media μ (entrenamiento)</th>
                <th>Desv. Est. σ</th>
                <th>Coeficiente β</th>
                <th style={{ minWidth: 160 }}>Importancia relativa*</th>
              </tr>
            </thead>
            <tbody>
              {Object.keys(MODEL.coef)
                .sort((a, b) => Math.abs(MODEL.coef[b]) - Math.abs(MODEL.coef[a]))
                .map((feat) => {
                  const imp = ((Math.abs(MODEL.coef[feat]) / totalCoefAbs) * 100).toFixed(1);
                  const pos = MODEL.coef[feat] >= 0;
                  return (
                    <tr key={feat}>
                      <td>
                        <div className="feat-name">{FEAT_LABELS[feat]}</div>
                      </td>
                      <td className="num">{MODEL.mean[feat].toFixed(4)}</td>
                      <td className="num">{MODEL.std[feat].toFixed(4)}</td>
                      <td className={`num ${pos ? "pos" : "neg"}`}>
                        {pos ? "+" : ""}{MODEL.coef[feat].toFixed(4)}
                      </td>
                      <td>
                        <div className="imp-bar-row">
                          <span>{imp}%</span>
                          <div className="imp-track">
                            <div className="imp-fill" style={{ width: `${parseFloat(imp) * 5}%` }} />
                          </div>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              <tr className="total-row">
                <td><strong>Intercepto β₀</strong></td>
                <td colSpan={2} className="num">—</td>
                <td className="num pos"><strong>+104.9438</strong></td>
                <td>—</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p className="params-note">
          * Importancia relativa basada en valor absoluto de coeficientes estandarizados.
          No equivale a significancia estadística (p-valor). Variables con β positivo alto
          tienden a incrementar el monto aprobado cuando el solicitante supera la media del dataset.
          El coeficiente de PropertyValue (β=73.017) es el más influyente porque el valor de la
          propiedad tiene alta correlación lineal con el monto financiable.
        </p>
      </div>
    </>
  );
}

// ─────────────────────────────────────────────
// SUBCOMPONENTES
// ─────────────────────────────────────────────
function Field({ label, children }) {
  return (
    <div className="field">
      <label>{label}</label>
      {children}
    </div>
  );
}

function MetricCard({ label, value, small }) {
  return (
    <div className="metric-card">
      <div className="metric-label">{label}</div>
      <div className={`metric-value${small ? " small" : ""}`}>{value}</div>
    </div>
  );
}

function ModelStat({ label, value, note, accent }) {
  return (
    <div className={`model-stat${accent ? " accent" : ""}`}>
      <div className="model-stat-label">{label}</div>
      <div className="model-stat-value">{value}</div>
      {note && <div className="model-stat-note">{note}</div>}
    </div>
  );
}

function RiskCard({ label, value, rating, formula, detail }) {
  return (
    <div className="risk-card">
      <div className="risk-card-label">{label}</div>
      <div className="risk-card-value">{value}</div>
      <span className={`risk-badge ${rating.cls}`}>{rating.label}</span>
      {detail && <div className="risk-card-detail">{detail}</div>}
      {formula && <div className="risk-card-formula">{formula}</div>}
    </div>
  );
}
