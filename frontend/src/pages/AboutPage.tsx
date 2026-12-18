import { Card, PageHeader } from "../components/ui";

const Section = ({ title, children }: { title: string; children: React.ReactNode }) => (
  <Card title={title}><div className="space-y-2 text-sm leading-relaxed text-slate-700">{children}</div></Card>
);

export default function AboutPage() {
  return (
    <>
      <PageHeader title="About PHISH-X" subtitle="An Ensemble Machine Learning Approach for Phishing URL Detection and Classification" />
      <div className="space-y-6">
        <Section title="Objective">
          <p>Classify website records as <strong>Phishing</strong> or <strong>Legitimate</strong> by combining three classifiers in a hard-voting ensemble, and compare the ensemble against each individual classifier.</p>
        </Section>
        <Section title="Dataset">
          <p>UCI Phishing Websites Dataset (<code>Training Dataset.arff</code>): 30 pre-extracted input attributes and a binary <code>Result</code> target (−1 = Phishing, +1 = Legitimate). Feature names and allowed values are read from the ARFF header at run time.</p>
        </Section>
        <Section title="Data preprocessing">
          <p>The dataset is validated (types, missing values, duplicates, invalid values). The target is mapped to 0 = Phishing and 1 = Legitimate, and the data is split 80:20 with stratification and <code>random_state=42</code>. Duplicate records are reported but not removed.</p>
        </Section>
        <Section title="Feature selection">
          <p><code>SelectKBest</code> with Mutual Information keeps 20 of the 30 features. The selector is fitted on the training split only and reused for testing and prediction. Because all features are categorical, discrete mutual information is used, with a fixed random state for reproducibility.</p>
        </Section>
        <Section title="Classifiers">
          <p><strong>Decision Tree</strong> (max_depth=5). <strong>Random Forest</strong> (100 trees, max_depth=5). <strong>KNN</strong> (5 neighbours, Minkowski distance) inside a pipeline with a scaler fitted on training data only.</p>
        </Section>
        <Section title="Hard Voting Ensemble">
          <p>A scikit-learn <code>VotingClassifier(voting="hard")</code> over all three classifiers; the predicted class is the majority vote.</p>
        </Section>
        <Section title="Evaluation metrics">
          <p>Accuracy, precision, recall, F1-score, confusion matrix, training time and prediction time, calculated from real predictions on the held-out test set with <strong>Phishing as the positive class</strong>.</p>
        </Section>
        <Section title="System workflow">
          <p>Dataset → validation → preprocessing → train/test split → feature selection → model training → hard voting ensemble → evaluation → prediction → visualisation.</p>
        </Section>
        <Section title="Limitations">
          <ul className="list-disc space-y-1 pl-5">
            <li>The models accept the 30 pre-extracted features, <strong>not raw URLs</strong>. Raw URL analysis is not implemented.</li>
            <li>The system cannot detect every phishing website; results describe performance on this dataset only.</li>
            <li>The dataset contains many duplicate rows, so some test records may be identical to training records, which can make measured performance optimistic.</li>
            <li>The ARFF file does not describe what each feature value means, so no descriptions are shown.</li>
            <li>Hard voting returns class labels only; no probability or confidence is produced.</li>
          </ul>
        </Section>
      </div>
    </>
  );
}
