import type {
  DecisionStep,
  ModelArtifact,
  PassengerInput,
  PredictionResult,
  TreeNode,
} from '../types/voyageiq';

const FEATURE_HUMAN_NAMES: Record<string, string> = {
  pclass: 'Passenger Class',
  sex_male: 'Sex (Male = 1, Female = 0)',
  age: 'Age (Years)',
  fare: 'Ticket Fare (£)',
};

export function validatePassengerInput(input: PassengerInput): string[] {
  const errors: string[] = [];
  if (![1, 2, 3].includes(input.pclass)) {
    errors.push('Passenger class must be 1, 2, or 3.');
  }
  if (input.sex !== 'female' && input.sex !== 'male') {
    errors.push('Gender must be female or male.');
  }
  if (input.age !== null && (Number.isNaN(input.age) || input.age < 0 || input.age > 100)) {
    errors.push('Age must be between 0 and 100 years.');
  }
  if (Number.isNaN(input.fare) || input.fare < 0 || input.fare > 600) {
    errors.push('Ticket fare must be between £0.00 and £600.00.');
  }
  return errors;
}

export function predictPassengerSurvival(
  artifact: ModelArtifact,
  input: PassengerInput
): PredictionResult {
  const imputedAgeUsed = input.age === null;
  const effectiveAge =
    input.age === null ? artifact.dataset.trainImputationMedians.age : input.age;

  const featureVector = {
    pclass: input.pclass,
    sex_male: input.sex === 'male' ? 1 : 0,
    age: effectiveAge,
    fare: input.fare,
  };

  const path: DecisionStep[] = [];
  let current: TreeNode = artifact.model.tree;

  while (true) {
    if (current.isLeaf || !current.feature || current.threshold === undefined) {
      path.push({
        nodeId: current.id,
        depth: current.depth,
        isLeaf: true,
        samples: current.samples,
        survivedCount: current.value[1],
        notSurvivedCount: current.value[0],
        probSurvived: current.probSurvived,
        gini: current.gini,
        summary: `Leaf #${current.id}: ${current.value[1]} of ${current.samples} training passengers survived (${(
          current.probSurvived * 100
        ).toFixed(1)}%)`,
      });
      break;
    }

    const val = featureVector[current.feature];
    const goLeft = val <= current.threshold;
    const direction = goLeft ? '<=' : '>';
    const humanFeature = FEATURE_HUMAN_NAMES[current.feature] ?? current.feature;

    let readableRule = `${humanFeature} = ${val.toFixed(2)} ${direction} ${current.threshold.toFixed(2)}`;
    if (current.feature === 'sex_male') {
      readableRule =
        val === 0
          ? 'Sex is Female (sex_male = 0 <= 0.50)'
          : 'Sex is Male (sex_male = 1 > 0.50)';
    }

    path.push({
      nodeId: current.id,
      depth: current.depth,
      isLeaf: false,
      feature: current.feature,
      featureValue: val,
      threshold: current.threshold,
      direction,
      samples: current.samples,
      survivedCount: current.value[1],
      notSurvivedCount: current.value[0],
      probSurvived: current.probSurvived,
      gini: current.gini,
      summary: readableRule,
    });

    current = goLeft ? current.left! : current.right!;
  }

  return {
    predictedClass: current.predictedClass,
    probSurvived: current.probSurvived,
    probNotSurvived: Number((1 - current.probSurvived).toFixed(6)),
    imputedAgeUsed,
    effectiveAge,
    path,
    leafNodeId: current.id,
  };
}
