import { useState } from 'react';
import rawArtifact from './data/modelArtifact.json';
import type { ModelArtifact } from './types/voyageiq';
import { PredictorView } from './components/PredictorView';
import { EvaluationView } from './components/EvaluationView';
import { EdaView } from './components/EdaView';
import { DeliverablesView } from './components/DeliverablesView';

type TabKey = 'predictor' | 'evaluation' | 'eda' | 'deliverables';

const artifact = rawArtifact as unknown as ModelArtifact;

const NAV_ITEMS: Array<{ id: TabKey; label: string }> = [
  { id: 'predictor', label: 'Predictor' },
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'eda', label: 'Exploratory Analysis' },
  { id: 'deliverables', label: 'Project Files' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('predictor');

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Three-Zone Top Bar */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single-element Wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('predictor')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            VoyageIQ
          </button>

          {/* Zone 2: Single-line Nav Links */}
          <nav
            className="hidden md:flex items-center gap-6"
            aria-label="Primary sections"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-slate-900 text-slate-900'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={() =>
                setActiveTab(
                  activeTab === 'deliverables' ? 'predictor' : 'deliverables'
                )
              }
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {activeTab === 'deliverables'
                ? 'Open Predictor'
                : 'Export Code'}
            </button>
          </div>
        </div>

        {/* Mobile Nav Row */}
        <div className="md:hidden border-t border-slate-100 px-4 py-2 flex items-center gap-4 overflow-x-auto">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`text-xs font-medium py-1 whitespace-nowrap shrink-0 ${
                activeTab === item.id
                  ? 'text-slate-900 underline underline-offset-4'
                  : 'text-slate-500'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        {activeTab === 'predictor' && (
          <PredictorView
            artifact={artifact}
            onNavigateEvaluation={() => setActiveTab('evaluation')}
          />
        )}
        {activeTab === 'evaluation' && <EvaluationView artifact={artifact} />}
        {activeTab === 'eda' && <EdaView artifact={artifact} />}
        {activeTab === 'deliverables' && <DeliverablesView />}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-7xl mx-auto px-6 py-5 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            VoyageIQ · Explainable Passenger Survival Prediction System
          </span>
          <span className="tabular-nums">
            Seaborn Titanic Dataset (n={artifact.dataset.totalPassengers}) ·
            80/20 Stratified Split · DecisionTreeClassifier (max_depth=4)
          </span>
        </div>
      </footer>
    </div>
  );
}
