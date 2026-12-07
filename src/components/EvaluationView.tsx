import React, { useState } from 'react';
import { Info } from 'lucide-react';
import type { ModelArtifact } from '../types/voyageiq';

interface EvaluationViewProps {
  artifact: ModelArtifact;
}

export const EvaluationView: React.FC<EvaluationViewProps> = ({ artifact }) => {
  const { model, dataset } = artifact;
  const [selectedDepth, setSelectedDepth] = useState<number>(4);

  const selectedDepthMetric =
    model.depthExperiment.find((d) => d.depth === selectedDepth) ??
    model.depthExperiment[3];

  const [[tn, fp], [fn, tp]] = model.confusionMatrix;
  const cr = model.classificationReport;

  // SVG dimensions for Depth 1-12 chart
  const chartW = 680;
  const chartH = 260;
  const padL = 48;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const innerW = chartW - padL - padR;
  const innerH = chartH - padT - padB;
  const minAcc = 72;
  const maxAcc = 98;

  const xPos = (depth: number) => padL + ((depth - 1) / 11) * innerW;
  const yPos = (acc: number) =>
    padT + ((maxAcc - acc) / (maxAcc - minAcc)) * innerH;

  const trainPoints = model.depthExperiment
    .map((d) => `${xPos(d.depth)},${yPos(d.trainAccuracy)}`)
    .join(' ');
  const testPoints = model.depthExperiment
    .map((d) => `${xPos(d.depth)},${yPos(d.testAccuracy)}`)
    .join(' ');

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-6">
        <p className="text-xs font-medium text-slate-500 mb-2">
          Held-Out Evaluation · n={dataset.testCount} Stratified Test Passengers ·
          random_state={model.randomState}
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">
          Model Evaluation & Overfitting Analysis
        </h1>
        <p className="mt-2 text-sm text-slate-600 max-w-3xl leading-relaxed">
          Evaluation of the leak-free Decision Tree Classifier (max_depth=4)
          against the majority-class baseline, alongside a depth sweep from 1 to
          12 to pinpoint where memorization begins.
        </p>
      </div>

      {/* Top Row: Confusion Matrix & Feature Importance */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Confusion Matrix */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-slate-900">
              Confusion Matrix (Test Set, n={dataset.testCount})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Compares actual survival outcomes against max_depth=4 predictions
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center text-xs">
            <div />
            <div className="py-2 font-medium text-slate-600">
              Pred: Not Survived
            </div>
            <div className="py-2 font-medium text-slate-600">
              Pred: Survived
            </div>

            <div className="flex items-center justify-end pr-2 font-medium text-slate-600">
              Actual: Not Survived
            </div>
            <div className="p-4 rounded-lg bg-slate-900 text-white">
              <p className="font-mono text-2xl font-bold tabular-nums">{tn}</p>
              <p className="text-[11px] text-slate-300 mt-1">True Negative</p>
            </div>
            <div className="p-4 rounded-lg bg-red-50 border border-red-200 text-red-900">
              <p className="font-mono text-2xl font-bold tabular-nums">{fp}</p>
              <p className="text-[11px] text-red-700 mt-1">False Positive</p>
            </div>

            <div className="flex items-center justify-end pr-2 font-medium text-slate-600">
              Actual: Survived
            </div>
            <div className="p-4 rounded-lg bg-amber-50 border border-amber-200 text-amber-900">
              <p className="font-mono text-2xl font-bold tabular-nums">{fn}</p>
              <p className="text-[11px] text-amber-700 mt-1">False Negative</p>
            </div>
            <div className="p-4 rounded-lg bg-emerald-600 text-white">
              <p className="font-mono text-2xl font-bold tabular-nums">{tp}</p>
              <p className="text-[11px] text-emerald-100 mt-1">True Positive</p>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-4 text-xs text-slate-600">
            <div>
              <span className="font-medium text-slate-800">
                Majority Baseline:
              </span>{' '}
              <span className="font-mono tabular-nums">
                {model.majorityBaselineAccuracy.toFixed(2)}%
              </span>
            </div>
            <div>
              <span className="font-medium text-slate-800">
                Probability MSE:
              </span>{' '}
              <span className="font-mono tabular-nums">
                {model.testMse.toFixed(4)}
              </span>
            </div>
          </div>
        </div>

        {/* Classification Report & Feature Importance */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between space-y-6">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Classification Report
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 mb-4">
              Per-class precision, recall, F1-score, and sample support
            </p>

            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2.5 text-left font-medium">Class</th>
                    <th className="py-2.5 text-right font-medium">Precision</th>
                    <th className="py-2.5 text-right font-medium">Recall</th>
                    <th className="py-2.5 text-right font-medium">F1-Score</th>
                    <th className="py-2.5 text-right font-medium">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums text-slate-800">
                  <tr>
                    <td className="py-2.5 font-sans font-medium text-slate-900">
                      Not Survived (0)
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.notSurvived.precision.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.notSurvived.recall.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.notSurvived.f1.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">{cr.notSurvived.support}</td>
                  </tr>
                  <tr>
                    <td className="py-2.5 font-sans font-medium text-slate-900">
                      Survived (1)
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.survived.precision.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.survived.recall.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.survived.f1.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">{cr.survived.support}</td>
                  </tr>
                  <tr className="bg-slate-50/70">
                    <td className="py-2.5 font-sans font-medium text-slate-700">
                      Macro Average
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.macroAvg.precision.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.macroAvg.recall.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.macroAvg.f1.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">{cr.macroAvg.support}</td>
                  </tr>
                  <tr>
                    <td className="py-2.5 font-sans font-medium text-slate-700">
                      Weighted Average
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.weightedAvg.precision.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.weightedAvg.recall.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">
                      {cr.weightedAvg.f1.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right">{cr.weightedAvg.support}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* Feature Importances */}
          <div className="border-t border-slate-100 pt-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              Feature Importance (Gini Impurity Reduction)
            </h3>
            <div className="space-y-3">
              {model.featureImportances.map((fi) => (
                <div key={fi.feature}>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="font-medium text-slate-700">{fi.label}</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {fi.percentage.toFixed(2)}%
                    </span>
                  </div>
                  <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-blue-700 rounded-full"
                      style={{ width: `${fi.percentage}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Depth 1-12 Overfitting Experiment */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-100 pb-4 mb-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Tree Depth Tuning (1 to 12): Underfitting vs. Overfitting
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any depth node on the chart or selector to inspect train/test
              generalization gap
            </p>
          </div>

          <div className="flex items-center gap-4 text-xs">
            <span className="inline-flex items-center gap-1.5 text-slate-700">
              <span className="w-3 h-0.5 bg-blue-700 inline-block" />
              Training Accuracy
            </span>
            <span className="inline-flex items-center gap-1.5 text-slate-700">
              <span className="w-3 h-0.5 bg-emerald-600 inline-block" />
              Testing Accuracy
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div className="lg:col-span-8">
            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Training vs Testing Accuracy across tree depths 1 to 12"
            >
              {/* Horizontal Gridlines */}
              {[75, 80, 85, 90, 95].map((tick) => (
                <g key={tick}>
                  <line
                    x1={padL}
                    x2={chartW - padR}
                    y1={yPos(tick)}
                    y2={yPos(tick)}
                    stroke="#E2E8F0"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 8}
                    y={yPos(tick) + 4}
                    textAnchor="end"
                    className="fill-slate-400 text-[11px] font-mono"
                  >
                    {tick}%
                  </text>
                </g>
              ))}

              {/* Selected depth vertical highlight */}
              <line
                x1={xPos(selectedDepth)}
                x2={xPos(selectedDepth)}
                y1={padT}
                y2={chartH - padB}
                stroke="#0F172A"
                strokeWidth={1.5}
                strokeDasharray="4 3"
              />

              {/* Train & Test Polylines */}
              <polyline
                fill="none"
                stroke="#1D4ED8"
                strokeWidth={2.5}
                points={trainPoints}
              />
              <polyline
                fill="none"
                stroke="#059669"
                strokeWidth={2.5}
                points={testPoints}
              />

              {/* Interactive points */}
              {model.depthExperiment.map((d) => (
                <g
                  key={d.depth}
                  className="cursor-pointer"
                  onClick={() => setSelectedDepth(d.depth)}
                >
                  <circle
                    cx={xPos(d.depth)}
                    cy={yPos(d.trainAccuracy)}
                    r={selectedDepth === d.depth ? 5.5 : 3.5}
                    fill="#1D4ED8"
                    stroke="#FFFFFF"
                    strokeWidth={1.5}
                  />
                  <circle
                    cx={xPos(d.depth)}
                    cy={yPos(d.testAccuracy)}
                    r={selectedDepth === d.depth ? 5.5 : 3.5}
                    fill="#059669"
                    stroke="#FFFFFF"
                    strokeWidth={1.5}
                  />
                  <text
                    x={xPos(d.depth)}
                    y={chartH - 10}
                    textAnchor="middle"
                    className={`text-[11px] font-mono ${
                      selectedDepth === d.depth
                        ? 'fill-slate-900 font-bold'
                        : 'fill-slate-500'
                    }`}
                  >
                    {d.depth}
                  </text>
                </g>
              ))}
            </svg>
          </div>

          {/* Selected Depth Detail Box */}
          <div className="lg:col-span-4 bg-slate-50 border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">
                Inspecting Tree Depth
              </span>
              <span className="font-mono text-sm font-bold text-slate-900">
                max_depth = {selectedDepthMetric.depth}
              </span>
            </div>

            <div className="space-y-2.5 text-xs border-t border-slate-200 pt-3">
              <div className="flex justify-between">
                <span className="text-slate-600">Train Accuracy</span>
                <span className="font-mono font-semibold tabular-nums text-blue-700">
                  {selectedDepthMetric.trainAccuracy.toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Test Accuracy</span>
                <span className="font-mono font-semibold tabular-nums text-emerald-700">
                  {selectedDepthMetric.testAccuracy.toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Generalization Gap</span>
                <span
                  className={`font-mono font-semibold tabular-nums ${
                    selectedDepthMetric.gap > 5
                      ? 'text-red-700'
                      : 'text-slate-900'
                  }`}
                >
                  +{selectedDepthMetric.gap.toFixed(2)} pp
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Test Probability MSE</span>
                <span className="font-mono font-semibold tabular-nums text-slate-900">
                  {selectedDepthMetric.testMse.toFixed(4)}
                </span>
              </div>
            </div>

            <div className="text-xs text-slate-600 leading-relaxed border-t border-slate-200 pt-3">
              {selectedDepthMetric.depth <= 2
                ? 'Underfitting: too few splits to separate passenger class and age groups.'
                : selectedDepthMetric.depth <= 4
                ? 'Optimal zone: peak 82.12% test accuracy with a compact +2.15 pp generalization gap.'
                : selectedDepthMetric.depth <= 6
                ? 'Plateauing test accuracy while training fit continues creeping upward.'
                : 'Overfitting: training accuracy approaches 94.4% by memorizing noise, degrading test generalization and probability MSE.'}
            </div>
          </div>
        </div>
      </div>

      {/* Honest Evaluation & Limitations */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <div className="flex items-center gap-2 text-slate-900">
            <Info className="w-4 h-4 text-slate-500 shrink-0" />
            <h3 className="text-sm font-semibold">
              Why Accuracy Alone Is Insufficient
            </h3>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            In the Titanic manifest, 61.62% of passengers did not survive. A
            trivial majority-class baseline predicting non-survival for every
            passenger achieves <strong>61.45% test accuracy</strong> with zero
            ability to identify survivors (0.00 recall). Reporting the confusion
            matrix, class-level precision (0.7761), recall (0.7536), F1-score
            (0.7647), and Probability MSE (0.1478) ensures both error asymmetry
            and probability calibration are evaluated honestly.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Honest Model Limitations
          </h3>
          <ul className="text-xs text-slate-600 space-y-1.5 list-disc pl-4 leading-relaxed">
            <li>
              Reflects 1912 historical evacuation behavior (&ldquo;women and
              children first&rdquo;, deck class access), not modern maritime
              risk.
            </li>
            <li>
              177 of 891 passengers lacked recorded ages and were imputed with
              the training median (29.0 years).
            </li>
            <li>
              Shallow decision trees output stepwise leaf proportions rather than
              smooth continuous probabilities.
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
};
