import { useEffect, useState } from 'react';
import { api, type EvalReport, type LungCheck, type ModelCard as Card } from '../api';
import { Icon } from '../components/Icon';
import { pct } from '../lib/format';
import { useApp } from '../lib/store';

const SET_NAMES: Record<string, { name: string; note: string }> = {
  internal_test: { name: 'Internal test', note: 'Held-out films from the training sources. Optimistic: shares scanners and processing with training.' },
  montgomery: { name: 'Montgomery County, USA', note: 'External site, never trained on. Small (58 TB), clinically read labels.' },
  india_dadb: { name: 'New Delhi TB institute (DA/DB), India', note: 'External site, never trained on. Two digital X-ray machines, each with both TB and non-TB films. Small (125 TB).' },
  pakistan: { name: 'Pakistan hospital set', note: 'External site, never trained on. Its TB and normal films come from visibly different sources (photographed films vs clean digital), so AUC here partly measures source. 83% TB.' },
};

/** What differs between the networks the TB model can run on. */
interface NetworkText {
  contrast: string;
  network: string;
  threshold: string;
  heatmap: string;
  chosen: string;
  limits: string[];
}

const DENSENET_LIMITS = [
  'Thresholds do not transfer between hospitals. Calibrate on local confirmed films.',
  'Much weaker on photographed or digitised analogue films (Pakistan set). Validate on your own films first if you read those.',
  'Writing or marks over the lung fields raise the score. Read annotated films yourself.',
];

const DENSENET: NetworkText = {
  contrast: 'Contrast is normalised (CLAHE).',
  network: 'A DenseNet-121 pretrained on ImageNet scores the crop for TB.',
  threshold: 'on validation films',
  heatmap: 'Grad-CAM shows which regions raised the score. On films with radiologist-marked lesions its hottest point lands on a lesion about a third of the time, so treat it as a pointer, not an outline.',
  chosen: 'Montgomery and the Pakistan set were never used for training. The model was chosen by validation AUC; the external sets were looked at during development, so they are not fully untouched.',
  limits: DENSENET_LIMITS,
};

const NETWORKS: Record<string, NetworkText> = {
  densenet121: DENSENET,
  densenet121_cxr: {
    ...DENSENET,
    network: 'A DenseNet-121 pretrained on ~800k chest X-rays from many hospitals (TorchXRayVision) scores the crop for TB.',
    heatmap: 'Grad-CAM shows which regions raised the score. On films with radiologist-marked lesions its hottest point lands on a lesion about half of the time, so treat it as a pointer, not an outline.',
    limits: [
      ...DENSENET_LIMITS,
      "Some digital X-ray machines' films score high without TB: on one New Delhi machine 79% of normal films were flagged, and the cause is not yet known. Calibrate on local films before relying on the flag.",
      'The chest-X-ray backbone was pretrained on sets that include research-only licences (CheXpert, MIMIC-CXR). Check before clinical or commercial use.',
    ],
  },
  rad_dino: {
    contrast: 'The film keeps its own contrast.',
    network: "RAD-DINO, a network that Microsoft trained on 880,000 chest X-rays, reads the crop. A classifier on top gives each of 100 parts of the lungs a TB score, and the film's score comes from all of them.",
    threshold: 'at training hospitals that were each left out in turn',
    heatmap: 'The heatmap shows which parts of the lungs gave the film its score, from blue (little) to red (a lot). On a film with a low score it stays faint or empty. On films with radiologist-marked lesions its hottest point lands on a lesion about nine times in ten, but it can miss a second one.',
    chosen: 'None of the films in the table above were used for training. But the recipe was chosen by its results at five hospitals left out in turn, which include Montgomery, New Delhi and most of the internal test films. So those results may flatter the model a little.',
    limits: [
      'Other lung disease is often flagged too: in tests 70% of pneumonia films, 68% of COVID-19 films and 83% of silicosis films. A flag means "read this first", not "this is TB".',
      'The default threshold fits new hospitals better than before, but not fully. At five hospitals left out of training it found 91% to 100% of TB films and flagged 1% to 59% of the others. Calibrate on local confirmed films.',
      'Photographed films, and small films that are also compressed, score too high: in tests it flagged 92% and 85% of those without TB. It still ranks them well, so a site that reads such films needs a threshold of its own.',
      'RAD-DINO is shared for research only, and its makers say it is not meant for clinical practice. Settle that with them before clinical or commercial use.',
    ],
  },
};

const ci = (v?: [number, number]) => (v ? ` (${pct(v[0], 1)}–${pct(v[1], 1)})` : '');
const auc = (r: EvalReport) => (r.auc === undefined ? '—' : `${r.auc.toFixed(3)}${r.auc_ci95 ? ` (${r.auc_ci95[0].toFixed(3)}–${r.auc_ci95[1].toFixed(3)})` : ''}`);

export function ModelCard() {
  const { info } = useApp();
  const [card, setCard] = useState<Card | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.modelCard().then(setCard, (e: Error) => setError(e.message));
  }, []);

  const evaluation = card?.evaluation ?? null;
  const sets = evaluation ? Object.entries(evaluation).filter(([, r]) => r && typeof r === 'object' && 'n' in r) : [];
  const training = card?.config.training;
  const text = NETWORKS[card?.config.architecture ?? ''] ?? DENSENET;
  const subgroups = evaluation?.internal_test?.flag_rate_by_subgroup;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Model card</h1>
          <p>What this model is for, how it was trained, and how it performed on hospitals it never saw.</p>
        </div>
        {info && <span className="pill info"><Icon name="shield" size={12} /> {info.version}</span>}
      </div>
      {error && <div className="banner critical"><Icon name="alert" /> {error}</div>}

      <div className="grid cols-2">
        <div className="card">
          <div className="card-head"><h2>Intended use</h2></div>
          <div className="card-body prose">
            <p>
              Re-order a chest X-ray reading queue so films with TB-suggestive findings are read first when reading capacity is the
              bottleneck, as in community TB screening programmes.
            </p>
            <ul>
              <li><b>Is:</b> a triage aid for adult frontal (PA/AP) chest films.</li>
              <li><b>Is not:</b> a diagnosis. Every film, flagged or not, still needs a clinician's read.</li>
              <li><b>Is not</b> validated for children, lateral views, or a population it has not been calibrated on.</li>
            </ul>
          </div>
        </div>
        <div className="card">
          <div className="card-head"><h2>How it works</h2></div>
          <div className="card-body prose">
            <ul>
              <li>A lung-segmentation U-Net crops each film to the lung fields. {text.contrast}</li>
              <li>{text.network}</li>
              <li>The flag threshold is set for {info ? pct(info.target_sensitivity) : '95%'} sensitivity {text.threshold}. A site can calibrate its own.</li>
              <li>{text.heatmap}</li>
              <li>An out-of-distribution check warns on films unlike the training data.</li>
              {card?.lung_check && <li>A second check labels films that are not flagged for TB but show lung changes.</li>}
            </ul>
          </div>
        </div>
      </div>

      <h2 className="section-title">Performance</h2>
      <div className="card">
        <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {!evaluation ? (
            <div className="banner"><Icon name="info" /> <span>No evaluation report found for this model (models/model_card.json).</span></div>
          ) : (
            <>
              <div className="table-scroll" style={{ maxHeight: 'none' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Evaluation set</th>
                      <th className="num">Films (TB)</th>
                      <th className="num">AUC (95% CI)</th>
                      <th className="num">Sensitivity at default threshold</th>
                      <th className="num">Specificity at default threshold</th>
                      <th className="num">Specificity at 90% sens.*</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sets.map(([key, r]) => (
                      <tr key={key}>
                        <td>
                          <b>{SET_NAMES[key]?.name ?? key}</b>
                          <div className="subtle" style={{ fontSize: 12 }}>{SET_NAMES[key]?.note}</div>
                        </td>
                        <td className="num">{r.n.toLocaleString()} ({r.n_tb.toLocaleString()})</td>
                        <td className="num">{auc(r)}</td>
                        <td className="num">{pct(r.sensitivity, 1)}{ci(r.sensitivity_ci95)}</td>
                        <td className="num">{pct(r.specificity, 1)}{ci(r.specificity_ci95)}</td>
                        <td className="num">{r.operating_points ? pct(r.operating_points.sens_90?.specificity, 1) : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {evaluation.internal_test?.auc_within_source && (
                <WithinSource data={evaluation.internal_test.auc_within_source} />
              )}
              <p className="subtle" style={{ fontSize: 12.5 }}>
                *Threshold chosen on the same set it is measured on, so a best case for what site calibration can reach. The gap between
                the default-threshold columns and this one is why each site should calibrate.
              </p>
            </>
          )}
        </div>
      </div>

      {evaluation && card?.previous && <VersionComparison current={evaluation} previous={card.previous} version={info?.version ?? 'This model'} />}

      {subgroups && (
        <>
          <h2 className="section-title">Flag rate by group (internal test)</h2>
          <div className="card">
            <div className="card-body">
              <div className="table-scroll" style={{ maxHeight: 'none' }}>
                <table className="data-table">
                  <thead><tr><th>Source / group</th><th className="num">Films</th><th className="num">Flagged</th></tr></thead>
                  <tbody>
                    {Object.entries(subgroups).map(([g, v]) => (
                      <tr key={g}><td>{g.replaceAll('_', ' ').replace('/', ' / ')}</td><td className="num">{v.n}</td><td className="num">{pct(v.flag_rate, 1)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="subtle" style={{ fontSize: 12.5, marginTop: 8 }}>
                For TB groups this is sensitivity; for everything else, the false-alarm rate. "sick but no tb" films (other lung disease)
                are the hardest negatives a screening queue sees.
              </p>
            </div>
          </div>
        </>
      )}

      {card?.lung_check && <SecondCheck check={card.lung_check} />}

      <h2 className="section-title">Training data and limitations</h2>
      <div className="grid cols-2">
        <div className="card">
          <div className="card-head"><h3>Training data</h3></div>
          <div className="card-body prose">
            {training?.sources ? (
              <dl className="kv">
                {Object.entries(training.sources).map(([k, n]) => (
                  <div key={k} style={{ display: 'contents' }}><dt>{TRAIN_SOURCE_NAMES[k] ?? k}</dt><dd className="tnum">{n.toLocaleString()} films</dd></div>
                ))}
              </dl>
            ) : (
              <p>Kaggle TB Chest Radiography Database (RSNA, Belarus, NLM Shenzhen) and the NLM Shenzhen set.</p>
            )}
            {training?.lowres_copies && (
              <p style={{ marginTop: 10 }}>
                Plus {(training.lowres_copies.per_class * 2).toLocaleString()} of these films shrunk to {training.lowres_copies.side_px} px
                ({training.lowres_copies.per_class.toLocaleString()} per class), so that blur alone does not read as TB.
              </p>
            )}
            <p className="subtle" style={{ marginTop: 10, fontSize: 12.5 }}>
              {text.chosen} Val/test films that duplicated a training film were removed.
            </p>
          </div>
        </div>
        <div className="card">
          <div className="card-head"><h3>Known limitations</h3></div>
          <div className="card-body prose">
            <ul>
              <li>Source shortcuts: in public data the TB label is partly confounded with the hospital, so some of what the model learned is scanner style, not disease.</li>
              <li>Not validated on a South African clinic population, on children, or on films with HIV-associated atypical TB presentation.</li>
              <li>The out-of-distribution check catches non-chest images, not subtle site shift.</li>
              {text.limits.map((limit) => <li key={limit}>{limit}</li>)}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

/** Same evaluation sets, previous deployed model vs this one. */
function VersionComparison({ current, previous, version }: {
  current: Record<string, EvalReport>;
  previous: { version: string; evaluation: Record<string, EvalReport> };
  version: string;
}) {
  const keys = Object.keys(current).filter((k) => current[k]?.auc !== undefined && previous.evaluation[k]?.auc !== undefined);
  if (!keys.length) return null;
  const spec90 = (r: EvalReport) => r.operating_points?.sens_90?.specificity;
  return (
    <>
      <h2 className="section-title">Compared with the previous model</h2>
      <div className="card">
        <div className="card-body">
          <div className="table-scroll" style={{ maxHeight: 'none' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Evaluation set</th>
                  <th className="num">AUC, {previous.version}</th>
                  <th className="num">AUC, {version}</th>
                  <th className="num">Spec. at 90% sens., previous</th>
                  <th className="num">Spec. at 90% sens., this</th>
                </tr>
              </thead>
              <tbody>
                {keys.map((k) => {
                  const a = previous.evaluation[k];
                  const b = current[k];
                  return (
                    <tr key={k}>
                      <td><b>{SET_NAMES[k]?.name ?? k}</b></td>
                      <td className="num">{auc(a)}</td>
                      <td className="num"><b>{auc(b)}</b></td>
                      <td className="num">{pct(spec90(a), 1)}</td>
                      <td className="num"><b>{pct(spec90(b), 1)}</b></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="subtle" style={{ fontSize: 12.5, marginTop: 8 }}>
            Both models were scored on the same films.
          </p>
        </div>
      </div>
    </>
  );
}

/** The groups of films the second check was tested on, in the order the page lists them. */
const CHECK_GROUP_NAMES: Record<string, string> = {
  'pneumonia, RSNA': 'Pneumonia (RSNA, USA)',
  'other abnormality, RSNA': 'Other abnormalities (RSNA, USA)',
  'COVID-19, Arkansas': 'COVID-19 (Arkansas, USA)',
  'COVID-19, journals': 'COVID-19 (published cases)',
  'sick but not TB, TBX11K': 'Sick but not TB (TBX11K, China)',
  silicosis: 'Silicosis (published cases)',
  'silicosis with TB': 'Silicosis with TB (published cases)',
  'TB, internal test': 'TB (internal test)',
  'TB, montgomery': 'TB (Montgomery, USA)',
  'TB, india_dadb': 'TB (New Delhi, India)',
  'TB, pakistan': 'TB (Pakistan)',
  'healthy, TBX11K': 'Healthy (TBX11K, China)',
  'normal, RSNA': 'Normal (RSNA, USA)',
  "normal, RSNA (TB set's copies)": 'Normal (RSNA, internal test)',
  'not TB, montgomery': 'Not TB (Montgomery, USA)',
  'not TB, india_dadb': 'Not TB (New Delhi, India)',
};

/** What the "Lung changes" label adds to the TB flags, for each group of test films. */
function SecondCheck({ check }: { check: LungCheck }) {
  const order = Object.keys(CHECK_GROUP_NAMES);
  const rows = [...check.results].sort((a, b) => order.indexOf(a.group) - order.indexOf(b.group));
  return (
    <>
      <h2 className="section-title">Second check: lung changes</h2>
      <div className="card">
        <div className="card-body">
          <p className="prose">
            Films that are not flagged for TB get the label <b>Lung changes</b> when they do not look healthy. It comes from a second
            classifier on the same image features, which learned to tell any lung disease, TB included, from healthy lungs. It never
            changes a TB score or flag.
          </p>
          <div className="table-scroll" style={{ maxHeight: 'none', margin: '12px 0' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Test films</th>
                  <th className="num">Films</th>
                  <th className="num">Flagged for TB</th>
                  <th className="num">Labelled "Lung changes"</th>
                  <th className="num">Neither</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.group}>
                    <td>{CHECK_GROUP_NAMES[r.group] ?? r.group}</td>
                    <td className="num">{r.films.toLocaleString()}</td>
                    <td className="num">{pct(r.flagged / r.films)}</td>
                    <td className="num">{pct(r.labelled / r.films)}</td>
                    <td className="num">{pct((r.films - r.flagged - r.labelled) / r.films)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="prose">
            <ul>
              <li>It cannot tell which disease a film shows, and it does not reduce false TB flags.</li>
              <li>A film with neither flag nor label can still be abnormal.</li>
              <li>
                Its cut-off comes from the training hospitals. In New Delhi it labels most of the films without TB that are not flagged.
                Check it on local films before relying on it.
              </li>
              <li>
                It learned from RSNA's hospital, so expect less than the RSNA rows elsewhere. It never saw COVID-19, silicosis or the
                Montgomery, New Delhi and Pakistan films.
              </li>
            </ul>
          </div>
          <p className="subtle" style={{ marginTop: 10, fontSize: 12.5 }}>
            TB flags: {check.tb_model}, default threshold. Trained on {check.trained_on}.
          </p>
        </div>
      </div>
    </>
  );
}

const TRAIN_SOURCE_NAMES: Record<string, string> = {
  tbx11k: 'TBX11K (healthy, sick but not TB, TB)',
  kaggle_rsna: 'Kaggle TB database: RSNA (normal)',
  rsna: 'RSNA pneumonia challenge (pneumonia, other abnormalities)',
  kaggle_shenzhen: 'Kaggle TB database: "NLM" portion',
  kaggle_belarus: 'Kaggle TB database: Belarus (TB)',
  shenzhen: 'NLM Shenzhen set',
};

const SOURCE_NAMES: Record<string, string> = {
  tbx11k: 'TBX11K (Chinese hospitals; not-TB includes other lung disease)',
  kaggle_shenzhen: 'Kaggle "NLM" portion',
};

/** AUC inside each internal-test source that has both classes: scanner shared, so closer to pure disease signal. */
function WithinSource({ data }: { data: NonNullable<EvalReport['auc_within_source']> }) {
  return (
    <div>
      <h3 style={{ fontSize: 13, margin: '4px 0 6px' }}>Internal test, within one source</h3>
      <p className="subtle" style={{ fontSize: 12.5, marginBottom: 6 }}>
        Pooled AUC rewards telling hospitals apart when their TB share differs. Inside one source both classes share the scanner,
        so this is the cleaner measure of TB detection.
      </p>
      <table className="data-table">
        <thead><tr><th>Source</th><th className="num">Films (TB)</th><th className="num">AUC (95% CI)</th></tr></thead>
        <tbody>
          {Object.entries(data).map(([k, r]) => (
            <tr key={k}>
              <td>{SOURCE_NAMES[k] ?? k}</td>
              <td className="num">{r.n.toLocaleString()} ({r.n_tb})</td>
              <td className="num">{r.auc.toFixed(3)} ({r.auc_ci95[0].toFixed(3)}–{r.auc_ci95[1].toFixed(3)})</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
