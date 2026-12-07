import React, { useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  GitBranch,
  RotateCcw,
  XCircle,
} from 'lucide-react';
import type {
  ModelArtifact,
  PassengerClass,
  PassengerInput,
  PassengerSex,
  PredictionResult,
  TreeNode,
} from '../types/voyageiq';
import {
  predictPassengerSurvival,
  validatePassengerInput,
} from '../utils/treePredictor';

interface PredictorViewProps {
  artifact: ModelArtifact;
  onNavigateEvaluation: () => void;
}

const PRESETS: Array<{
  label: string;
  input: PassengerInput;
}> = [
  {
    label: '1st Class Female (Age 28, £84)',
    input: { pclass: 1, sex: 'female', age: 28, fare: 84.15 },
  },
  {
    label: '3rd Class Male (Age 25, £7.90)',
    input: { pclass: 3, sex: 'male', age: 25, fare: 7.9 },
  },
  {
    label: '3rd Class Child (Age 4, £21)',
    input: { pclass: 3, sex: 'male', age: 4, fare: 21.08 },
  },
];

function TreeOutlineNode({
  node,
  activeIds,
}: {
  node: TreeNode;
  activeIds: Set<number>;
}) {
  const isActive = activeIds.has(node.id);
  const survPct = (node.probSurvived * 100).toFixed(1);

  return (
    <div className="text-xs">
      <div
        className={`flex items-center justify-between gap-3 px-3 py-1.5 rounded-md transition-colors ${
          isActive
            ? 'bg-blue-50 text-slate-900 font-medium border border-blue-200'
            : 'text-slate-600'
        }`}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono text-[11px] text-slate-400 tabular-nums shrink-0">
            #{node.id}
          </span>
          {node.isLeaf ? (
            <span className="truncate">
              Leaf: {node.predictedClass === 1 ? 'Survived' : 'Did Not Survive'}
            </span>
          ) : (
            <span className="font-mono truncate">
              {node.feature === 'sex_male'
                ? 'sex_male <= 0.5'
                : `${node.feature} <= ${node.threshold?.toFixed(2)}`}
            </span>
          )}
        </div>
        <span className="font-mono tabular-nums text-[11px] text-slate-500 shrink-0">
          n={node.samples} · {survPct}% surv
        </span>
      </div>
      {!node.isLeaf && (node.left || node.right) && (
        <div className="ml-4 pl-3 mt-1 space-y-1 border-l border-slate-200">
          {node.left && (
            <div>
              <div className="text-[11px] text-slate-400 pl-1 mb-0.5">
                True (&le;)
              </div>
              <TreeOutlineNode node={node.left} activeIds={activeIds} />
            </div>
          )}
          {node.right && (
            <div>
              <div className="text-[11px] text-slate-400 pl-1 mb-0.5">
                False (&gt;)
              </div>
              <TreeOutlineNode node={node.right} activeIds={activeIds} />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export const PredictorView: React.FC<PredictorViewProps> = ({
  artifact,
  onNavigateEvaluation,
}) => {
  const [pclass, setPclass] = useState<PassengerClass>(1);
  const [sex, setSex] = useState<PassengerSex>('female');
  const [age, setAge] = useState<number>(29);
  const [unknownAge, setUnknownAge] = useState<boolean>(false);
  const [fareInput, setFareInput] = useState<string>('32.20');
  const [errors, setErrors] = useState<string[]>([]);
  const [showTreeMap, setShowTreeMap] = useState<boolean>(false);

  const [result, setResult] = useState<PredictionResult>(() =>
    predictPassengerSurvival(artifact, {
      pclass: 1,
      sex: 'female',
      age: 29,
      fare: 32.2,
    })
  );

  const handlePredict = (e: React.FormEvent) => {
    e.preventDefault();
    const parsedFare = Number(fareInput);
    const candidate: PassengerInput = {
      pclass,
      sex,
      age: unknownAge ? null : age,
      fare: parsedFare,
    };
    const validation = validatePassengerInput(candidate);
    if (validation.length > 0) {
      setErrors(validation);
      return;
    }
    setErrors([]);
    setResult(predictPassengerSurvival(artifact, candidate));
  };

  const applyPreset = (preset: PassengerInput) => {
    setPclass(preset.pclass);
    setSex(preset.sex);
    if (preset.age === null) {
      setUnknownAge(true);
    } else {
      setUnknownAge(false);
      setAge(preset.age);
    }
    setFareInput(preset.fare.toFixed(2));
    setErrors([]);
    setResult(predictPassengerSurvival(artifact, preset));
  };

  const handleReset = () => {
    applyPreset({ pclass: 2, sex: 'male', age: 29, fare: 14.45 });
  };

  const activeNodeIds = new Set(result.path.map((s) => s.nodeId));
  const survivalPct = (result.probSurvived * 100).toFixed(1);
  const nonSurvivalPct = (result.probNotSurvived * 100).toFixed(1);
  const survived = result.predictedClass === 1;

  return (
    <div className="space-y-8">
      {/* Editorial Intro */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-6">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-slate-500 mb-2">
            Supervised Classification · Seaborn Titanic Manifest · max_depth=4
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
            Explainable Passenger Survival Prediction
          </h1>
          <p className="mt-2 text-sm text-slate-600 leading-relaxed">
            Configure passenger class, gender, age, and ticket fare to inspect
            calibrated leaf probabilities and the exact Decision Tree split path
            learned from 712 stratified training records.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => applyPreset(preset.input)}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-100 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main 2-column Prediction Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left Column: Passenger Input Form */}
        <form
          onSubmit={handlePredict}
          className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between"
        >
          <div className="space-y-6">
            <div className="flex items-center justify-between border-b border-slate-100 pb-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Passenger Input Form
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Four core features matching the trained pipeline
                </p>
              </div>
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </div>

            {/* Passenger Class */}
            <div>
              <label className="block text-sm font-medium text-slate-800 mb-2">
                Passenger Class (pclass)
              </label>
              <div className="grid grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-lg">
                {([1, 2, 3] as PassengerClass[]).map((cls) => (
                  <button
                    key={cls}
                    type="button"
                    onClick={() => setPclass(cls)}
                    className={`py-2 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                      pclass === cls
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {cls === 1 ? '1st Class' : cls === 2 ? '2nd Class' : '3rd Class'}
                  </button>
                ))}
              </div>
            </div>

            {/* Gender */}
            <div>
              <label className="block text-sm font-medium text-slate-800 mb-2">
                Gender (sex)
              </label>
              <div className="grid grid-cols-2 gap-1.5 p-1 bg-slate-100 rounded-lg">
                {(['female', 'male'] as PassengerSex[]).map((option) => (
                  <button
                    key={option}
                    type="button"
                    onClick={() => setSex(option)}
                    className={`py-2 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                      sex === option
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {option === 'female' ? 'Female' : 'Male'}
                  </button>
                ))}
              </div>
            </div>

            {/* Age Slider */}
            <div>
              <div className="flex items-center justify-between mb-2">
                <label
                  htmlFor="age-slider"
                  className="text-sm font-medium text-slate-800"
                >
                  Age (Years)
                </label>
                <span className="font-mono text-sm font-semibold text-slate-900 tabular-nums">
                  {unknownAge
                    ? `${artifact.dataset.trainImputationMedians.age.toFixed(1)} yrs (Median)`
                    : `${age.toFixed(1)} yrs`}
                </span>
              </div>
              <input
                id="age-slider"
                type="range"
                min={0.5}
                max={80}
                step={0.5}
                disabled={unknownAge}
                value={age}
                onChange={(e) => setAge(Number(e.target.value))}
                className="w-full accent-slate-900 cursor-pointer disabled:opacity-40"
              />
              <div className="flex items-center justify-between text-[11px] text-slate-400 mt-1 tabular-nums">
                <span>0.5 yrs</span>
                <span>40.0 yrs</span>
                <span>80.0 yrs</span>
              </div>
              <label className="mt-3 inline-flex items-center gap-2 text-xs text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={unknownAge}
                  onChange={(e) => setUnknownAge(e.target.checked)}
                  className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
                />
                Age unknown (impute with training median{' '}
                {artifact.dataset.trainImputationMedians.age} yrs)
              </label>
            </div>

            {/* Fare Input */}
            <div>
              <div className="flex items-center justify-between mb-2">
                <label
                  htmlFor="fare-input"
                  className="text-sm font-medium text-slate-800"
                >
                  Ticket Fare (£)
                </label>
                <span className="text-xs text-slate-500 tabular-nums">
                  Range: £0.00 – £512.33
                </span>
              </div>
              <div className="relative">
                <span className="absolute left-3.5 top-1/2 -translate-y-1/2 text-sm text-slate-500 font-mono">
                  £
                </span>
                <input
                  id="fare-input"
                  type="number"
                  min={0}
                  max={600}
                  step="0.01"
                  value={fareInput}
                  onChange={(e) => setFareInput(e.target.value)}
                  className="w-full pl-8 pr-4 py-2.5 text-sm font-mono tabular-nums text-slate-900 bg-white border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-slate-900 focus:border-slate-900"
                />
              </div>
              <div className="flex flex-wrap items-center gap-3 mt-2 text-xs text-slate-500">
                <span>Median fares:</span>
                <button
                  type="button"
                  onClick={() => setFareInput('7.92')}
                  className="underline decoration-slate-300 hover:text-slate-900 cursor-pointer tabular-nums"
                >
                  3rd £7.92
                </button>
                <button
                  type="button"
                  onClick={() => setFareInput('14.45')}
                  className="underline decoration-slate-300 hover:text-slate-900 cursor-pointer tabular-nums"
                >
                  Fleet £14.45
                </button>
                <button
                  type="button"
                  onClick={() => setFareInput('60.29')}
                  className="underline decoration-slate-300 hover:text-slate-900 cursor-pointer tabular-nums"
                >
                  1st £60.29
                </button>
              </div>
            </div>

            {errors.length > 0 && (
              <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-700 space-y-1">
                {errors.map((err) => (
                  <div key={err} className="flex items-center gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    <span>{err}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <button
            type="submit"
            className="mt-6 w-full py-3 px-5 bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium rounded-lg transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap cursor-pointer"
          >
            Predict Survival
            <ArrowRight className="w-4 h-4" />
          </button>
        </form>

        {/* Right Column: Prediction Output & Explainable Path */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between space-y-6">
          {/* Outcome Indicator */}
          <div>
            <div className="flex items-center justify-between border-b border-slate-100 pb-4 mb-5">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Prediction & Decision Explanation
                </h2>
                <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                  Evaluated at Leaf #{result.leafNodeId} · Effective age{' '}
                  {result.effectiveAge.toFixed(1)} yrs
                  {result.imputedAgeUsed ? ' (training median imputed)' : ''}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowTreeMap((prev) => !prev)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-slate-900 border border-slate-200 rounded-lg px-3 py-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <GitBranch className="w-3.5 h-3.5" />
                {showTreeMap ? 'Hide Tree Map' : 'Inspect Full Tree'}
              </button>
            </div>

            <div
              className={`flex items-start justify-between gap-4 p-5 rounded-lg border ${
                survived
                  ? 'bg-emerald-50/70 border-emerald-200'
                  : 'bg-red-50/70 border-red-200'
              }`}
            >
              <div className="flex items-start gap-3.5">
                {survived ? (
                  <CheckCircle2 className="w-6 h-6 text-emerald-600 shrink-0 mt-0.5" />
                ) : (
                  <XCircle className="w-6 h-6 text-red-600 shrink-0 mt-0.5" />
                )}
                <div>
                  <p className="text-xs font-medium text-slate-600">
                    Predicted Outcome
                  </p>
                  <p
                    className={`text-2xl font-bold tracking-tight mt-0.5 ${
                      survived ? 'text-emerald-800' : 'text-red-800'
                    }`}
                  >
                    {survived ? 'Survived' : 'Did Not Survive'}
                  </p>
                  <p className="text-xs text-slate-600 mt-1">
                    Classification threshold at 50.0% leaf survival proportion
                  </p>
                </div>
              </div>

              <div className="text-right shrink-0">
                <p className="text-xs font-medium text-slate-600">
                  Survival Probability
                </p>
                <p className="text-3xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                  {survivalPct}%
                </p>
              </div>
            </div>

            {/* Probability Bar */}
            <div className="mt-5">
              <div className="flex items-center justify-between text-xs text-slate-600 mb-1.5 tabular-nums">
                <span>Survival: {survivalPct}%</span>
                <span>Non-Survival: {nonSurvivalPct}%</span>
              </div>
              <div className="w-full h-3 bg-red-100 rounded-md overflow-hidden flex">
                <div
                  className="h-full bg-emerald-600 transition-all duration-200"
                  style={{ width: `${survivalPct}%` }}
                />
              </div>
            </div>
          </div>

          {/* Explainable Decision Path */}
          {!showTreeMap ? (
            <div className="border-t border-slate-100 pt-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                Decision Path Traversed ({result.path.length} steps)
              </h3>
              <ol className="space-y-2">
                {result.path.map((step, index) => (
                  <li
                    key={step.nodeId}
                    className="flex items-center justify-between gap-4 py-2 px-3 rounded-lg bg-slate-50 border border-slate-100 text-xs"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <span className="font-mono text-slate-400 tabular-nums shrink-0">
                        0{index + 1}
                      </span>
                      <span
                        className={`truncate ${
                          step.isLeaf
                            ? 'font-semibold text-slate-900'
                            : 'text-slate-700'
                        }`}
                      >
                        {step.summary}
                      </span>
                    </div>
                    <span className="font-mono tabular-nums text-slate-500 shrink-0">
                      n={step.samples} · gini={step.gini.toFixed(3)}
                    </span>
                  </li>
                ))}
              </ol>
            </div>
          ) : (
            <div className="border-t border-slate-100 pt-5 max-h-80 overflow-y-auto pr-1">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                Full Decision Tree Map (Active Path Highlighted)
              </h3>
              <TreeOutlineNode
                node={artifact.model.tree}
                activeIds={activeNodeIds}
              />
            </div>
          )}

          <div className="border-t border-slate-100 pt-4 flex items-center justify-between text-xs text-slate-500">
            <span>
              Predictions use the frozen training-fold pipeline (zero retraining on
              inference).
            </span>
            <button
              type="button"
              onClick={onNavigateEvaluation}
              className="font-medium text-slate-900 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              View Evaluation Metrics
            </button>
          </div>
        </div>
      </div>

      {/* Full-Width 4-Column KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Test Set Accuracy</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {artifact.model.testAccuracy.toFixed(2)}%
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            +{(artifact.model.testAccuracy - artifact.model.majorityBaselineAccuracy).toFixed(2)}{' '}
            pp vs. {artifact.model.majorityBaselineAccuracy.toFixed(2)}% baseline
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Survived Precision / Recall</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {artifact.model.classificationReport.survived.precision.toFixed(3)} /{' '}
            {artifact.model.classificationReport.survived.recall.toFixed(3)}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            {artifact.model.confusionMatrix[1][1]} TP ·{' '}
            {artifact.model.confusionMatrix[0][1]} FP ·{' '}
            {artifact.model.confusionMatrix[1][0]} FN
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Survived F1-Score</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {artifact.model.classificationReport.survived.f1.toFixed(4)}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            Macro avg F1:{' '}
            {artifact.model.classificationReport.macroAvg.f1.toFixed(4)}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Probability MSE (Brier)</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {artifact.model.testMse.toFixed(4)}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            Train acc {artifact.model.trainAccuracy.toFixed(2)}% (gap +
            {(artifact.model.trainAccuracy - artifact.model.testAccuracy).toFixed(2)}{' '}
            pp)
          </p>
        </div>
      </div>
    </div>
  );
};
