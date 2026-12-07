export type PassengerClass = 1 | 2 | 3;
export type PassengerSex = 'female' | 'male';

export interface PassengerInput {
  pclass: PassengerClass;
  sex: PassengerSex;
  age: number | null;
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
  value: [number, number];
  gini: number;
  probSurvived: number;
  predictedClass: 0 | 1;
  left?: TreeNode;
  right?: TreeNode;
}

export interface DecisionStep {
  nodeId: number;
  depth: number;
  isLeaf: boolean;
  feature?: string;
  featureValue?: number;
  threshold?: number;
  direction?: '<=' | '>';
  samples: number;
  survivedCount: number;
  notSurvivedCount: number;
  probSurvived: number;
  gini: number;
  summary: string;
}

export interface PredictionResult {
  predictedClass: 0 | 1;
  probSurvived: number;
  probNotSurvived: number;
  imputedAgeUsed: boolean;
  effectiveAge: number;
  path: DecisionStep[];
  leafNodeId: number;
}

export interface DepthMetric {
  depth: number;
  trainAccuracy: number;
  testAccuracy: number;
  gap: number;
  testMse: number;
}

export interface ClassReportRow {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelArtifact {
  dataset: {
    name: string;
    totalPassengers: number;
    trainCount: number;
    testCount: number;
    survivedCount: number;
    nonSurvivedCount: number;
    overallSurvivalRate: number;
    missingValues: Record<string, number>;
    trainImputationMedians: {
      age: number;
      fare: number;
    };
    ageStats: {
      min: number;
      median: number;
      mean: number;
      max: number;
    };
    fareStats: {
      min: number;
      median: number;
      mean: number;
      max: number;
    };
  };
  eda: {
    byClass: Array<{
      pclass: number;
      label: string;
      total: number;
      survived: number;
      died: number;
      survivalRate: number;
    }>;
    bySex: Array<{
      sex: string;
      label: string;
      total: number;
      survived: number;
      died: number;
      survivalRate: number;
    }>;
    byClassAndSex: Array<{
      pclass: number;
      sex: string;
      total: number;
      survived: number;
      survivalRate: number;
    }>;
    ageBins: Array<{
      range: string;
      total: number;
      survived: number;
      died: number;
      survivalRate: number;
    }>;
  };
  model: {
    algorithm: string;
    maxDepth: number;
    randomState: number;
    split: string;
    majorityBaselineAccuracy: number;
    trainAccuracy: number;
    testAccuracy: number;
    testMse: number;
    confusionMatrix: [[number, number], [number, number]];
    classificationReport: {
      notSurvived: ClassReportRow;
      survived: ClassReportRow;
      macroAvg: ClassReportRow;
      weightedAvg: ClassReportRow;
    };
    featureImportances: Array<{
      feature: string;
      label: string;
      importance: number;
      percentage: number;
    }>;
    depthExperiment: DepthMetric[];
    tree: TreeNode;
  };
}
