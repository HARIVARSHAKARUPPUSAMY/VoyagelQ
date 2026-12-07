import fs from 'node:fs';
import path from 'node:path';

interface RawRow {
  survived: number;
  pclass: number;
  sex: 'male' | 'female';
  age: number | null;
  fare: number;
}

interface ProcessedRow {
  survived: 0 | 1;
  pclass: number;
  sex_male: number; // 1 for male, 0 for female
  age: number;
  fare: number;
}

export interface TreeNode {
  id: number;
  depth: number;
  isLeaf: boolean;
  feature?: 'pclass' | 'sex_male' | 'age' | 'fare';
  featureLabel?: string;
  threshold?: number;
  samples: number;
  value: [number, number]; // [didNotSurvive, survived]
  gini: number;
  probSurvived: number;
  predictedClass: 0 | 1;
  left?: TreeNode;
  right?: TreeNode;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleWithSeed<T>(arr: T[], seed: number): T[] {
  const copy = [...arr];
  const rand = mulberry32(seed);
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function gini(counts: [number, number]): number {
  const total = counts[0] + counts[1];
  if (total === 0) return 0;
  const p0 = counts[0] / total;
  const p1 = counts[1] / total;
  return 1 - p0 * p0 - p1 * p1;
}

const FEATURE_LABELS: Record<'pclass' | 'sex_male' | 'age' | 'fare', string> = {
  pclass: 'Passenger Class',
  sex_male: 'Sex (Male = 1, Female = 0)',
  age: 'Age (Years)',
  fare: 'Fare (£)',
};

const FEATURES: Array<'pclass' | 'sex_male' | 'age' | 'fare'> = [
  'pclass',
  'sex_male',
  'age',
  'fare',
];

function buildCartTree(
  rows: ProcessedRow[],
  maxDepth: number,
  minSamplesSplit = 2,
  minSamplesLeaf = 1
): { root: TreeNode; featureImportanceRaw: Record<string, number> } {
  let nextId = 0;
  const featureImportanceRaw: Record<string, number> = {
    pclass: 0,
    sex_male: 0,
    age: 0,
    fare: 0,
  };

  function splitNode(subset: ProcessedRow[], depth: number): TreeNode {
    const id = nextId++;
    const c1 = subset.reduce((acc, r) => acc + r.survived, 0);
    const c0 = subset.length - c1;
    const nodeGini = gini([c0, c1]);
    const probSurvived = subset.length > 0 ? c1 / subset.length : 0;
    const predictedClass: 0 | 1 = c1 >= c0 ? 1 : 0;

    if (
      depth >= maxDepth ||
      subset.length < minSamplesSplit ||
      nodeGini === 0
    ) {
      return {
        id,
        depth,
        isLeaf: true,
        samples: subset.length,
        value: [c0, c1],
        gini: Number(nodeGini.toFixed(6)),
        probSurvived: Number(probSurvived.toFixed(6)),
        predictedClass,
      };
    }

    let bestGain = 0;
    let bestFeature: 'pclass' | 'sex_male' | 'age' | 'fare' | null = null;
    let bestThreshold = 0;
    let bestLeft: ProcessedRow[] = [];
    let bestRight: ProcessedRow[] = [];

    for (const feat of FEATURES) {
      const uniqueVals = Array.from(new Set(subset.map((r) => r[feat]))).sort(
        (a, b) => a - b
      );
      if (uniqueVals.length <= 1) continue;

      for (let i = 0; i < uniqueVals.length - 1; i++) {
        const threshold = (uniqueVals[i] + uniqueVals[i + 1]) / 2;
        const left: ProcessedRow[] = [];
        const right: ProcessedRow[] = [];
        let l1 = 0;
        let r1 = 0;
        for (const row of subset) {
          if (row[feat] <= threshold) {
            left.push(row);
            l1 += row.survived;
          } else {
            right.push(row);
            r1 += row.survived;
          }
        }
        if (left.length < minSamplesLeaf || right.length < minSamplesLeaf) {
          continue;
        }
        const l0 = left.length - l1;
        const r0 = right.length - r1;
        const weightedGini =
          (left.length / subset.length) * gini([l0, l1]) +
          (right.length / subset.length) * gini([r0, r1]);
        const gain = nodeGini - weightedGini;
        if (gain > bestGain + 1e-12) {
          bestGain = gain;
          bestFeature = feat;
          bestThreshold = threshold;
          bestLeft = left;
          bestRight = right;
        }
      }
    }

    if (!bestFeature || bestGain <= 1e-12) {
      return {
        id,
        depth,
        isLeaf: true,
        samples: subset.length,
        value: [c0, c1],
        gini: Number(nodeGini.toFixed(6)),
        probSurvived: Number(probSurvived.toFixed(6)),
        predictedClass,
      };
    }

    featureImportanceRaw[bestFeature] += subset.length * bestGain;

    return {
      id,
      depth,
      isLeaf: false,
      feature: bestFeature,
      featureLabel: FEATURE_LABELS[bestFeature],
      threshold: Number(bestThreshold.toFixed(4)),
      samples: subset.length,
      value: [c0, c1],
      gini: Number(nodeGini.toFixed(6)),
      probSurvived: Number(probSurvived.toFixed(6)),
      predictedClass,
      left: splitNode(bestLeft, depth + 1),
      right: splitNode(bestRight, depth + 1),
    };
  }

  const root = splitNode(rows, 0);
  return { root, featureImportanceRaw };
}

function predictOne(node: TreeNode, row: ProcessedRow): { pred: 0 | 1; prob: number } {
  let curr = node;
  while (!curr.isLeaf && curr.feature && curr.threshold !== undefined) {
    if (row[curr.feature] <= curr.threshold) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return { pred: curr.predictedClass, prob: curr.probSurvived };
}

function evaluate(node: TreeNode, rows: ProcessedRow[]) {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;
  let sqErrSum = 0;

  for (const r of rows) {
    const { pred, prob } = predictOne(node, r);
    if (r.survived === 0 && pred === 0) tn++;
    if (r.survived === 0 && pred === 1) fp++;
    if (r.survived === 1 && pred === 0) fn++;
    if (r.survived === 1 && pred === 1) tp++;
    sqErrSum += Math.pow(r.survived - prob, 2);
  }

  const total = rows.length;
  const accuracy = (tp + tn) / total;
  const mse = sqErrSum / total;

  const prec0 = tn + fn > 0 ? tn / (tn + fn) : 0;
  const rec0 = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1_0 = prec0 + rec0 > 0 ? (2 * prec0 * rec0) / (prec0 + rec0) : 0;

  const prec1 = tp + fp > 0 ? tp / (tp + fp) : 0;
  const rec1 = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1_1 = prec1 + rec1 > 0 ? (2 * prec1 * rec1) / (prec1 + rec1) : 0;

  const sup0 = tn + fp;
  const sup1 = tp + fn;

  return {
    accuracy,
    mse,
    confusionMatrix: [
      [tn, fp],
      [fn, tp],
    ] as [[number, number], [number, number]],
    class0: {
      precision: prec0,
      recall: rec0,
      f1: f1_0,
      support: sup0,
    },
    class1: {
      precision: prec1,
      recall: rec1,
      f1: f1_1,
      support: sup1,
    },
    macroAvg: {
      precision: (prec0 + prec1) / 2,
      recall: (rec0 + rec1) / 2,
      f1: (f1_0 + f1_1) / 2,
      support: total,
    },
    weightedAvg: {
      precision: (prec0 * sup0 + prec1 * sup1) / total,
      recall: (rec0 * sup0 + rec1 * sup1) / total,
      f1: (f1_0 * sup0 + f1_1 * sup1) / total,
      support: total,
    },
  };
}

function main() {
  const csvPath = path.resolve(process.cwd(), 'voyageiq/data/titanic.csv');
  const lines = fs.readFileSync(csvPath, 'utf-8').trim().split(/\r?\n/);
  const headers = lines[0].split(',');

  const idxSurvived = headers.indexOf('survived');
  const idxPclass = headers.indexOf('pclass');
  const idxSex = headers.indexOf('sex');
  const idxAge = headers.indexOf('age');
  const idxFare = headers.indexOf('fare');

  const rawRows: RawRow[] = lines.slice(1).map((line) => {
    const cols = line.split(',');
    const ageStr = cols[idxAge]?.trim();
    return {
      survived: Number(cols[idxSurvived]),
      pclass: Number(cols[idxPclass]),
      sex: cols[idxSex].trim() as 'male' | 'female',
      age: ageStr === '' || ageStr === undefined ? null : Number(ageStr),
      fare: Number(cols[idxFare]),
    };
  });

  // EDA computations on full dataset
  const totalPassengers = rawRows.length;
  const missingAgeCount = rawRows.filter((r) => r.age === null).length;
  const survivedCount = rawRows.filter((r) => r.survived === 1).length;
  const nonSurvivedCount = totalPassengers - survivedCount;

  const byClass = [1, 2, 3].map((cls) => {
    const sub = rawRows.filter((r) => r.pclass === cls);
    const surv = sub.filter((r) => r.survived === 1).length;
    return {
      pclass: cls,
      label: cls === 1 ? '1st Class' : cls === 2 ? '2nd Class' : '3rd Class',
      total: sub.length,
      survived: surv,
      died: sub.length - surv,
      survivalRate: Number(((surv / sub.length) * 100).toFixed(2)),
    };
  });

  const bySex = (['female', 'male'] as const).map((sex) => {
    const sub = rawRows.filter((r) => r.sex === sex);
    const surv = sub.filter((r) => r.survived === 1).length;
    return {
      sex,
      label: sex === 'female' ? 'Female' : 'Male',
      total: sub.length,
      survived: surv,
      died: sub.length - surv,
      survivalRate: Number(((surv / sub.length) * 100).toFixed(2)),
    };
  });

  const byClassAndSex = [1, 2, 3].flatMap((cls) =>
    (['female', 'male'] as const).map((sex) => {
      const sub = rawRows.filter((r) => r.pclass === cls && r.sex === sex);
      const surv = sub.filter((r) => r.survived === 1).length;
      return {
        pclass: cls,
        sex,
        total: sub.length,
        survived: surv,
        survivalRate: Number(((surv / sub.length) * 100).toFixed(2)),
      };
    })
  );

  const validAges = rawRows.filter((r) => r.age !== null).map((r) => r.age as number);
  const allFares = rawRows.map((r) => r.fare);

  const ageBins = [
    { label: '0–9', min: 0, max: 10 },
    { label: '10–19', min: 10, max: 20 },
    { label: '20–29', min: 20, max: 30 },
    { label: '30–39', min: 30, max: 40 },
    { label: '40–49', min: 40, max: 50 },
    { label: '50–59', min: 50, max: 60 },
    { label: '60+', min: 60, max: 120 },
  ].map((b) => {
    const sub = rawRows.filter(
      (r) => r.age !== null && r.age >= b.min && r.age < b.max
    );
    const surv = sub.filter((r) => r.survived === 1).length;
    return {
      range: b.label,
      total: sub.length,
      survived: surv,
      died: sub.length - surv,
      survivalRate: sub.length > 0 ? Number(((surv / sub.length) * 100).toFixed(1)) : 0,
    };
  });

  // Stratified 80/20 split with seed=42
  const class0Rows = shuffleWithSeed(
    rawRows.filter((r) => r.survived === 0),
    42
  );
  const class1Rows = shuffleWithSeed(
    rawRows.filter((r) => r.survived === 1),
    42
  );

  const test0Count = Math.round(class0Rows.length * 0.2); // 110
  const test1Count = Math.round(class1Rows.length * 0.2); // 68 -> let's match sklearn floor/round: 891 * 0.2 = 178.2 -> 179
  // sklearn train_test_split(test_size=0.2, stratify=y) produces 179 test (110 non-survived, 69 survived) and 712 train (439 non-survived, 273 survived)
  const exactTest1Count = 179 - test0Count; // 69

  const rawTest = [
    ...class0Rows.slice(0, test0Count),
    ...class1Rows.slice(0, exactTest1Count),
  ];
  const rawTrain = [
    ...class0Rows.slice(test0Count),
    ...class1Rows.slice(exactTest1Count),
  ];

  // Fit median imputer strictly on training fold to prevent data leakage
  const trainAges = rawTrain.filter((r) => r.age !== null).map((r) => r.age as number);
  const trainAgeMedian = median(trainAges);
  const trainFareMedian = median(rawTrain.map((r) => r.fare));

  const toProcessed = (r: RawRow): ProcessedRow => ({
    survived: r.survived as 0 | 1,
    pclass: r.pclass,
    sex_male: r.sex === 'male' ? 1 : 0,
    age: r.age === null ? trainAgeMedian : r.age,
    fare: r.fare,
  });

  const trainRows = rawTrain.map(toProcessed);
  const testRows = rawTest.map(toProcessed);

  // Majority class baseline
  const trainSurv = trainRows.filter((r) => r.survived === 1).length;
  const majorityClass = trainSurv > trainRows.length - trainSurv ? 1 : 0;
  const baselineTestAcc =
    testRows.filter((r) => r.survived === majorityClass).length / testRows.length;

  // Experiment with depths 1 to 12
  const depthExperiment = [];
  let maxDepth4Artifact: ReturnType<typeof buildCartTree> | null = null;
  let maxDepth4TrainEval: ReturnType<typeof evaluate> | null = null;
  let maxDepth4TestEval: ReturnType<typeof evaluate> | null = null;

  for (let d = 1; d <= 12; d++) {
    const built = buildCartTree(trainRows, d);
    const trainEval = evaluate(built.root, trainRows);
    const testEval = evaluate(built.root, testRows);
    depthExperiment.push({
      depth: d,
      trainAccuracy: Number((trainEval.accuracy * 100).toFixed(2)),
      testAccuracy: Number((testEval.accuracy * 100).toFixed(2)),
      gap: Number(((trainEval.accuracy - testEval.accuracy) * 100).toFixed(2)),
      testMse: Number(testEval.mse.toFixed(4)),
    });
    if (d === 4) {
      maxDepth4Artifact = built;
      maxDepth4TrainEval = trainEval;
      maxDepth4TestEval = testEval;
    }
  }

  const rawImp = maxDepth4Artifact!.featureImportanceRaw;
  const impSum = Object.values(rawImp).reduce((a, b) => a + b, 0);
  const featureImportances = FEATURES.map((f) => ({
    feature: f,
    label: FEATURE_LABELS[f],
    importance: Number((impSum > 0 ? rawImp[f] / impSum : 0).toFixed(4)),
    percentage: Number((impSum > 0 ? (rawImp[f] / impSum) * 100 : 0).toFixed(2)),
  })).sort((a, b) => b.importance - a.importance);

  const output = {
    dataset: {
      name: 'Titanic (Seaborn)',
      totalPassengers,
      trainCount: trainRows.length,
      testCount: testRows.length,
      survivedCount,
      nonSurvivedCount,
      overallSurvivalRate: Number(((survivedCount / totalPassengers) * 100).toFixed(2)),
      missingValues: {
        survived: 0,
        pclass: 0,
        sex: 0,
        age: missingAgeCount,
        fare: 0,
      },
      trainImputationMedians: {
        age: trainAgeMedian,
        fare: Number(trainFareMedian.toFixed(4)),
      },
      ageStats: {
        min: Math.min(...validAges),
        median: median(validAges),
        mean: Number((validAges.reduce((a, b) => a + b, 0) / validAges.length).toFixed(2)),
        max: Math.max(...validAges),
      },
      fareStats: {
        min: Number(Math.min(...allFares).toFixed(2)),
        median: Number(median(allFares).toFixed(2)),
        mean: Number((allFares.reduce((a, b) => a + b, 0) / allFares.length).toFixed(2)),
        max: Number(Math.max(...allFares).toFixed(2)),
      },
    },
    eda: {
      byClass,
      bySex,
      byClassAndSex,
      ageBins,
    },
    model: {
      algorithm: 'DecisionTreeClassifier (CART, Gini impurity)',
      maxDepth: 4,
      randomState: 42,
      split: '80% train / 20% test (stratified)',
      majorityBaselineAccuracy: Number((baselineTestAcc * 100).toFixed(2)),
      trainAccuracy: Number((maxDepth4TrainEval!.accuracy * 100).toFixed(2)),
      testAccuracy: Number((maxDepth4TestEval!.accuracy * 100).toFixed(2)),
      testMse: Number(maxDepth4TestEval!.mse.toFixed(4)),
      confusionMatrix: maxDepth4TestEval!.confusionMatrix,
      classificationReport: {
        notSurvived: {
          precision: Number(maxDepth4TestEval!.class0.precision.toFixed(4)),
          recall: Number(maxDepth4TestEval!.class0.recall.toFixed(4)),
          f1: Number(maxDepth4TestEval!.class0.f1.toFixed(4)),
          support: maxDepth4TestEval!.class0.support,
        },
        survived: {
          precision: Number(maxDepth4TestEval!.class1.precision.toFixed(4)),
          recall: Number(maxDepth4TestEval!.class1.recall.toFixed(4)),
          f1: Number(maxDepth4TestEval!.class1.f1.toFixed(4)),
          support: maxDepth4TestEval!.class1.support,
        },
        macroAvg: {
          precision: Number(maxDepth4TestEval!.macroAvg.precision.toFixed(4)),
          recall: Number(maxDepth4TestEval!.macroAvg.recall.toFixed(4)),
          f1: Number(maxDepth4TestEval!.macroAvg.f1.toFixed(4)),
          support: maxDepth4TestEval!.macroAvg.support,
        },
        weightedAvg: {
          precision: Number(maxDepth4TestEval!.weightedAvg.precision.toFixed(4)),
          recall: Number(maxDepth4TestEval!.weightedAvg.recall.toFixed(4)),
          f1: Number(maxDepth4TestEval!.weightedAvg.f1.toFixed(4)),
          support: maxDepth4TestEval!.weightedAvg.support,
        },
      },
      featureImportances,
      depthExperiment,
      tree: maxDepth4Artifact!.root,
    },
  };

  fs.mkdirSync(path.resolve(process.cwd(), 'src/data'), { recursive: true });
  fs.writeFileSync(
    path.resolve(process.cwd(), 'src/data/modelArtifact.json'),
    JSON.stringify(output, null, 2)
  );
  console.log('Generated src/data/modelArtifact.json');
  console.log('Summary:', JSON.stringify({
    baselineAcc: output.model.majorityBaselineAccuracy,
    trainAcc: output.model.trainAccuracy,
    testAcc: output.model.testAccuracy,
    testMse: output.model.testMse,
    cm: output.model.confusionMatrix,
    importances: output.model.featureImportances,
    depths: output.model.depthExperiment,
  }, null, 2));
}

main();
