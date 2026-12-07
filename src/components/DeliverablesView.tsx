import React, { useState } from 'react';
import { Check, Copy, Download, Terminal } from 'lucide-react';
import trainModelPy from '../../voyageiq/train_model.py?raw';
import appPy from '../../voyageiq/app.py?raw';
import requirementsTxt from '../../voyageiq/requirements.txt?raw';
import readmeMd from '../../voyageiq/README.md?raw';
import notebookIpynb from '../../voyageiq/notebooks/voyageiq_analysis.ipynb?raw';
import projectReportMd from '../../voyageiq/docs/project_report.md?raw';
import presentationSlidesMd from '../../voyageiq/docs/presentation_slides.md?raw';

interface DeliverableFile {
  id: string;
  path: string;
  title: string;
  description: string;
  content: string;
}

const DELIVERABLES: DeliverableFile[] = [
  {
    id: 'train_model',
    path: 'voyageiq/train_model.py',
    title: 'train_model.py',
    description:
      'Loads Seaborn Titanic data, runs EDA, executes leak-free 80/20 pipeline, tunes depths 1–12, saves plots & Joblib model.',
    content: trainModelPy,
  },
  {
    id: 'app',
    path: 'voyageiq/app.py',
    title: 'app.py (Streamlit)',
    description:
      'Interactive Streamlit dashboard loading models/voyageiq_model.joblib with validation and decision-path explanations.',
    content: appPy,
  },
  {
    id: 'requirements',
    path: 'voyageiq/requirements.txt',
    title: 'requirements.txt',
    description:
      'Pinned minimum Python dependencies (pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, streamlit).',
    content: requirementsTxt,
  },
  {
    id: 'readme',
    path: 'voyageiq/README.md',
    title: 'README.md',
    description:
      'Dataset-loading instructions, quickstart commands, evaluation summary, and honest model limitations.',
    content: readmeMd,
  },
  {
    id: 'notebook',
    path: 'voyageiq/notebooks/voyageiq_analysis.ipynb',
    title: 'voyageiq_analysis.ipynb',
    description:
      'Runnable Jupyter Notebook walking through EDA, baseline, depth sweep, confusion matrix, and serialization.',
    content: notebookIpynb,
  },
  {
    id: 'report',
    path: 'voyageiq/docs/project_report.md',
    title: 'project_report.md',
    description:
      'Formal academic & engineering project report covering methodology, metrics, and limitations.',
    content: projectReportMd,
  },
  {
    id: 'slides',
    path: 'voyageiq/docs/presentation_slides.md',
    title: 'presentation_slides.md',
    description:
      '10-slide PowerPoint presentation outline with visual chart placements and speaker notes.',
    content: presentationSlidesMd,
  },
];

export const DeliverablesView: React.FC = () => {
  const [activeId, setActiveId] = useState<string>('train_model');
  const [copied, setCopied] = useState<boolean>(false);

  const activeFile =
    DELIVERABLES.find((f) => f.id === activeId) ?? DELIVERABLES[0];

  const handleCopy = async () => {
    await navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = activeFile.path.split('/').pop() ?? 'file.txt';
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-6 flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-medium text-slate-500 mb-2">
            Python 3.10+ · Scikit-Learn · Joblib · Streamlit · Jupyter Notebook
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Project Deliverables & Source Code
          </h1>
          <p className="mt-2 text-sm text-slate-600 max-w-2xl leading-relaxed">
            Inspect, copy, or download the complete runnable Python project,
            Streamlit application, Jupyter Notebook, technical report, and
            presentation slides.
          </p>
        </div>

        <div className="bg-slate-900 text-slate-100 rounded-lg px-4 py-3 text-xs font-mono shrink-0">
          <div className="flex items-center gap-2 text-slate-400 mb-1">
            <Terminal className="w-3.5 h-3.5" />
            <span>Run locally inside voyageiq/</span>
          </div>
          <div>pip install -r requirements.txt</div>
          <div>python train_model.py &amp;&amp; streamlit run app.py</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* File List */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-3 space-y-1">
          {DELIVERABLES.map((file) => {
            const isSelected = file.id === activeFile.id;
            return (
              <button
                key={file.id}
                type="button"
                onClick={() => setActiveId(file.id)}
                className={`w-full text-left px-3.5 py-2.5 rounded-lg transition-colors cursor-pointer ${
                  isSelected
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                <div className="text-xs font-semibold">{file.title}</div>
                <div
                  className={`text-[11px] font-mono mt-0.5 truncate ${
                    isSelected ? 'text-slate-300' : 'text-slate-400'
                  }`}
                >
                  {file.path}
                </div>
              </button>
            );
          })}
        </div>

        {/* Source Viewer */}
        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 px-5 py-4 border-b border-slate-200">
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-slate-900 font-mono truncate">
                {activeFile.path}
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                {activeFile.description}
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 whitespace-nowrap cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
            </div>
          </div>

          <pre className="p-5 bg-slate-950 text-slate-100 text-xs font-mono overflow-x-auto max-h-[560px] leading-relaxed">
            <code>{activeFile.content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
};
