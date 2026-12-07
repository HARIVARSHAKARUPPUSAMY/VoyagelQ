import React from 'react';
import type { ModelArtifact } from '../types/voyageiq';

interface EdaViewProps {
  artifact: ModelArtifact;
}

export const EdaView: React.FC<EdaViewProps> = ({ artifact }) => {
  const { dataset, eda } = artifact;

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-6">
        <p className="text-xs font-medium text-slate-500 mb-2">
          sns.load_dataset(&quot;titanic&quot;) · {dataset.totalPassengers}{' '}
          Records · 5 Selected Columns
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">
          Exploratory Data Analysis
        </h1>
        <p className="mt-2 text-sm text-slate-600 max-w-3xl leading-relaxed">
          Summary statistics and historical survival distributions across
          passenger class, gender, age cohorts, and missing values computed
          directly from the Seaborn Titanic manifest.
        </p>
      </div>

      {/* Dataset Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Total Passengers</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {dataset.totalPassengers}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            {dataset.trainCount} train · {dataset.testCount} test (80/20)
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Overall Survival Rate</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {dataset.overallSurvivalRate.toFixed(2)}%
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            {dataset.survivedCount} survived · {dataset.nonSurvivedCount} died
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Missing Age Records</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {dataset.missingValues.age}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            19.87% missing · Imputed at {dataset.trainImputationMedians.age} yrs
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs text-slate-500">Ticket Fare Range</p>
          <p className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            £{dataset.fareStats.median.toFixed(2)}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            Median · Mean £{dataset.fareStats.mean.toFixed(2)} · Max £
            {dataset.fareStats.max.toFixed(2)}
          </p>
        </div>
      </div>

      {/* Survival by Class & Sex */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Survival Rate by Passenger Class
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Clear socio-economic gradient between upper, middle, and steerage
              decks
            </p>
          </div>
          <div className="space-y-4">
            {eda.byClass.map((row) => (
              <div key={row.pclass}>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-800">{row.label}</span>
                  <span className="font-mono tabular-nums text-slate-600">
                    {row.survived}/{row.total} survived ({row.survivalRate.toFixed(1)}%)
                  </span>
                </div>
                <div className="w-full h-3 bg-slate-100 rounded-md overflow-hidden">
                  <div
                    className="h-full bg-blue-700 rounded-md"
                    style={{ width: `${row.survivalRate}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Survival Rate by Gender
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Primary root-node split driver in the Decision Tree Classifier
            </p>
          </div>
          <div className="space-y-4">
            {eda.bySex.map((row) => (
              <div key={row.sex}>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-800">{row.label}</span>
                  <span className="font-mono tabular-nums text-slate-600">
                    {row.survived}/{row.total} survived ({row.survivalRate.toFixed(1)}%)
                  </span>
                </div>
                <div className="w-full h-3 bg-slate-100 rounded-md overflow-hidden">
                  <div
                    className={`h-full rounded-md ${
                      row.sex === 'female' ? 'bg-emerald-600' : 'bg-slate-600'
                    }`}
                    style={{ width: `${row.survivalRate}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-slate-100 pt-4">
            <h3 className="text-xs font-semibold text-slate-800 mb-2.5">
              Class &times; Gender Intersectional Breakdown
            </h3>
            <div className="grid grid-cols-3 gap-2 text-xs">
              {eda.byClassAndSex.map((item) => (
                <div
                  key={`${item.pclass}-${item.sex}`}
                  className="p-2.5 rounded-lg bg-slate-50 border border-slate-100"
                >
                  <p className="text-slate-500">
                    Class {item.pclass} · {item.sex === 'female' ? 'Female' : 'Male'}
                  </p>
                  <p className="font-mono font-bold tabular-nums text-slate-900 mt-0.5">
                    {item.survivalRate.toFixed(1)}%
                  </p>
                  <p className="text-[11px] text-slate-400 font-mono tabular-nums">
                    {item.survived}/{item.total}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Age Cohort Table */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="mb-4">
          <h2 className="text-base font-semibold text-slate-900">
            Survival Distribution by Age Cohort (Known Ages, n=714)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Children aged 0–9 experienced the highest cohort survival rate at 61.3%
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 text-left font-medium">Age Range</th>
                <th className="py-2.5 text-right font-medium">Total</th>
                <th className="py-2.5 text-right font-medium">Survived</th>
                <th className="py-2.5 text-right font-medium">Did Not Survive</th>
                <th className="py-2.5 text-right font-medium">Survival Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums text-slate-800">
              {eda.ageBins.map((bin) => (
                <tr key={bin.range} className="hover:bg-slate-50">
                  <td className="py-2.5 font-sans font-medium text-slate-900">
                    {bin.range} yrs
                  </td>
                  <td className="py-2.5 text-right">{bin.total}</td>
                  <td className="py-2.5 text-right text-emerald-700">
                    {bin.survived}
                  </td>
                  <td className="py-2.5 text-right text-red-700">{bin.died}</td>
                  <td className="py-2.5 text-right font-semibold">
                    {bin.survivalRate.toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
