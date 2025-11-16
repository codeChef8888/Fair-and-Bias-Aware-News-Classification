"use client";

import { useState, useEffect, useRef } from "react";
import TextareaAutosize from 'react-textarea-autosize';
import { ClassificationResponse, BiasResponse } from "@/types";
import { classifyText, detectBias } from "@/services/api";

import {
  ArrowRight,
  Loader2,
  AlertTriangle,
  CheckCircle,
  Brain,
  Landmark,
  Briefcase,
  Swords,
  Cpu,
  Ticket,
  HeartPulse,
  Newspaper,
  XCircle,
  Rocket,
  FlaskConical,
  BarChart3,
  Search,
} from "lucide-react";

// (Category styles and other constants remain the same)
const categoryStyles: Record<string, { color: string; icon: React.ElementType }> = {
  Politics: { color: "bg-red-100 text-red-800", icon: Landmark },
  Business: { color: "bg-green-100 text-green-800", icon: Briefcase },
  Sports: { color: "bg-yellow-100 text-yellow-800", icon: Swords },
  Tech: { color: "bg-blue-100 text-blue-800", icon: Cpu },
  Entertainment: { color: "bg-purple-100 text-purple-800", icon: Ticket },
  Health: { color: "bg-teal-100 text-teal-800", icon: HeartPulse },
  Default: { color: "bg-gray-100 text-gray-800", icon: Newspaper },
};

const biasAspectGroups = [
  'Identity & Group Bias',
  'Gender & Sexuality Bias',
  'Appearance & Physical Bias',
  'Socioeconomic & Age Bias',
  'Personal & Lifestyle Bias',
  'Cognitive Bias',
  'Specific Topics',
];

const classificationCategories = [
  'ARTS & CULTURE', 'BUSINESS', 'CRIME', 'DIVERSITY', 'EDUCATION',
  'ENTERTAINMENT', 'ENVIRONMENT', 'FOOD', 'HEALTH & WELLNESS', 'LIFESTYLE',
  'MEDIA', 'PARENTING', 'POLITICS', 'RELATIONSHIPS', 'RELIGION',
  'SCIENCE & TECH', 'SPORTS', 'STYLE & BEAUTY', 'TRAVEL', 'WEIRD NEWS',
  'WORLD NEWS'
];

export default function ClassifierForm() {
  const [text, setText] = useState("");
  const [modelType, setModelType] = useState("sklearn_naive_bayes");
  const [mode, setMode] = useState<"classification" | "bias">("classification");
  const [includeAspects, setIncludeAspects] = useState(true);
  const [results, setResults] = useState<Record<string, ClassificationResponse>>({});
  const [biasResult, setBiasResult] = useState<BiasResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inProgressModels, setInProgressModels] = useState<string[]>([]);
  const [justCompleted, setJustCompleted] = useState<string[]>([]);
  
  const resultsRef = useRef<HTMLDivElement>(null);
  const prevIsAnalyzing = useRef(false);

  const modelOptions = [
    { value: "scratch_naive_bayes", label: "Naive Bayes (Scratch)", icon: FlaskConical },
    { value: "sklearn_naive_bayes", label: "Naive Bayes (Sklearn)", icon: Rocket },
    { value: "logistic_regression", label: "Logistic Regression (Scratch)", icon: FlaskConical },
    { value: "logistic_regression_sklearn", label: "Logistic Regression (Sklearn)", icon: Rocket },
    { value: "svm_linear", label: "SVM Linear (Scratch)", icon: FlaskConical },
    { value: "svm_linear_sklearn", label: "SVM Linear (Sklearn)", icon: Rocket },
    { value: "lstm_custom", label: "LSTM (Custom)", icon: Brain },
  ];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResults({});
    setBiasResult(null);
    setInProgressModels([]);
    setJustCompleted([]);
    
    // --- FIX #1: START ---
    // We now check for bias mode explicitly
    if (mode === 'bias') {
      setIsLoading(true);
    } else if (modelType !== "all") {
      setIsLoading(true);
    }
    // --- FIX #1: END ---

    try {
      if (mode === 'bias') {
        const response = await detectBias({ text, with_aspects: includeAspects });
        setBiasResult(response);
      } else {
        if (modelType === "all") {
          setInProgressModels(modelOptions.map((m) => m.label));

          for (const m of modelOptions) {
            classifyText({ text, model_type: m.value })
              .then((res) => {
                setResults((prev) => ({ ...prev, [m.label]: res }));
                setInProgressModels((prev) => prev.filter((name) => name !== m.label));
                setJustCompleted((prev) => [...prev, m.label]);
                setTimeout(() => {
                  setJustCompleted((prev) => prev.filter((name) => name !== m.label));
                }, 2000); 
              })
              .catch(() => {
                setResults((prev) => ({
                  ...prev,
                  [m.label]: { category: "Error", confidence: 0 } as ClassificationResponse,
                }));
                setInProgressModels((prev) => prev.filter((name) => name !== m.label));
              });
          }
        } else {
          const response = await classifyText({ text, model_type: modelType });
          const modelLabel = modelOptions.find(m => m.value === modelType)?.label || modelType;
          setResults({ [modelLabel]: response });
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      // --- FIX #2: START ---
      // We also check for bias mode explicitly here
      if (mode === 'bias') {
        setIsLoading(false);
      } else if (modelType !== "all") {
        setIsLoading(false);
      }
      // --- FIX #2: END ---
    }
  };

  const totalModels = modelOptions.length;
  const completedModels = totalModels - inProgressModels.length;
  const progressPercent = totalModels > 0 ? (completedModels / totalModels) * 100 : 0;
  
  const isAnalyzing = isLoading || inProgressModels.length > 0;

  // This useEffect should now work correctly for all cases
  useEffect(() => {
    if (prevIsAnalyzing.current && !isAnalyzing && resultsRef.current) {
      if (Object.keys(results).length > 0 || biasResult || error) {
        resultsRef.current.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }
    }
    prevIsAnalyzing.current = isAnalyzing;
  }, [isAnalyzing, results, biasResult, error]);

  // (Helper components ProbabilityBar and ClassificationCard remain the same)
  // Helper component for bar charts
  const ProbabilityBar = ({ label, value, color = "bg-blue-500" }: { label: string, value: number, color?: string }) => (
    <div className="flex items-center gap-3 text-sm">
      <span className="w-24 truncate text-gray-500 dark:text-gray-400" title={label}>{label}</span>
      <div className="flex-1 h-4 bg-gray-200 dark:bg-gray-700 rounded-full overflow-hidden">
        <div
          className={`h-4 ${color} rounded-full transition-all duration-500`}
          style={{ width: `${value * 100}%` }}
        />
      </div>
      <span className="w-16 text-right font-medium text-gray-700 dark:text-gray-200">{(value * 100).toFixed(1)}%</span>
    </div>
  );

  // Helper for Result Cards
  const ClassificationCard = ({ modelLabel, res, isPending, isNew }: { modelLabel: string, res: ClassificationResponse, isPending: boolean, isNew: boolean }) => {
    const style = categoryStyles[res?.category] || categoryStyles.Default;
    const Icon = style.icon;

    return (
      <div
        className={`bg-white dark:bg-gray-800 shadow-xl rounded-2xl p-6 transition-all duration-300 hover:shadow-2xl hover:-translate-y-1 
          ${isNew ? "ring-2 ring-blue-500 ring-offset-2 ring-offset-gray-100 dark:ring-offset-gray-900" : ""}`}
      >
        <h4 className="text-sm font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">
          {modelLabel}
        </h4>

        {isPending ? (
          <div className="flex flex-col items-center justify-center h-36 gap-2 text-gray-500 dark:text-gray-400">
            <Loader2 className="h-8 w-8 animate-spin" />
            <span>Processing...</span>
          </div>
        ) : !res || res.category === "Error" ? (
          <div className="flex flex-col items-center justify-center h-36 gap-2 text-red-500">
            <XCircle className="h-8 w-8" />
            <span>Analysis Failed</span>
          </div>
        ) : (
          <>
            <div className="flex items-center justify-between mt-3">
              <div className="flex items-center gap-3">
                <Icon className={`h-8 w-8 ${style.color.split(' ')[1]}`} />
                <span className="text-xl font-bold text-gray-800 dark:text-gray-100">{res.category}</span>
              </div>
              <span className="text-3xl font-bold text-gray-900 dark:text-gray-100">
                {(res.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div className="mt-5">
              <p className="text-xs text-gray-500 dark:text-gray-400 mb-1">Confidence</p>
              <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2.5">
                <div
                  className={`h-2.5 rounded-full ${
                    res.confidence > 0.8
                      ? "bg-green-500"
                      : res.confidence > 0.5
                      ? "bg-yellow-400"
                      : "bg-red-500"
                  }`}
                  style={{ width: `${res.confidence * 100}%` }}
                ></div>
              </div>
            </div>
          </>
        )}
      </div>
    );
  };


  return (
    <main className="min-h-screen bg-gray-100 dark:bg-gray-950 text-gray-900 dark:text-gray-100 p-4 md:p-10">
      {/* Centering Wrapper */}
      <div className="max-w-7xl mx-auto">
        <div className="flex gap-8">
          
          {/* Main Content */}
          <div className="flex-1 max-w-4xl space-y-10">
            {/* Header */}
            <header className="text-center">
              <h1 className="text-4xl md:text-5xl font-extrabold tracking-tight">
                Advanced Text Analysis
              </h1>
              <p className="mt-4 text-lg text-gray-600 dark:text-gray-400">
                Using AI to classify news and detect media bias
              </p>
            </header>
          
            {/* Mode Toggle */}
            <div className="flex justify-center">
              <div className="inline-flex rounded-full bg-white dark:bg-gray-800 p-1 shadow-md">
                <button
                  onClick={() => setMode('classification')}
                  className={`px-5 py-2 rounded-full text-sm font-medium transition-colors ${
                    mode === 'classification' 
                    ? 'bg-blue-600 text-white shadow-lg' 
                    : 'text-gray-600 dark:text-gray-300 hover:bg-gray-50 dark:hover:bg-gray-700'
                  }`}
                >
                  <BarChart3 className="inline h-4 w-4 mr-2" />
                  Classification
                </button>
                <button
                  onClick={() => setMode('bias')}
                  className={`px-5 py-2 rounded-full text-sm font-medium transition-colors ${
                    mode === 'bias' 
                    ? 'bg-indigo-600 text-white shadow-lg' 
                    : 'text-gray-600 dark:text-gray-300 hover:bg-gray-50 dark:hover:bg-gray-700'
                  }`}
                >
                  <AlertTriangle className="inline h-4 w-4 mr-2" />
                  Bias Detection
                </button>
              </div>
            </div>

            {/* Form Card */}
            <div className="bg-white dark:bg-gray-800 shadow-2xl rounded-2xl p-6 md:p-8">
              <form onSubmit={handleSubmit} className="space-y-6">
                <div>
                  <label htmlFor="text" className="block text-sm font-medium text-gray-600 dark:text-gray-400 mb-2">
                    Text for Analysis
                  </label>
                  <TextareaAutosize
                    id="text"
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    className="w-full px-4 py-3 text-gray-900 dark:text-gray-100 bg-gray-50 dark:bg-gray-700 border
                      border-gray-300 dark:border-gray-600 rounded-lg shadow-sm text-base
                      focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                    minRows={5}
                    maxRows={15}
                    placeholder="Paste a news article, headline, or text snippet here..."
                    required
                  />
                </div>

                {mode === 'classification' ? (
                  <div>
                    <label htmlFor="model" className="block text-sm font-medium text-gray-600 dark:text-gray-400 mb-2">
                      Select Model
                    </label>
                    <select
                      id="model"
                      value={modelType}
                      onChange={(e) => setModelType(e.target.value)}
                      className="w-full px-4 py-3 text-gray-900 dark:text-gray-100 bg-gray-50 dark:bg-gray-700 border
                        border-gray-300 dark:border-gray-600 rounded-lg shadow-sm text-base cursor-pointer
                        focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                    >
                      {modelOptions.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                      <option value="all">🔍 Compare All Models</option>
                    </select>
                  </div>
                ) : (
                  <div>
                    <label className="block text-sm font-medium text-gray-600 dark:text-gray-400 mb-2">Bias Detection Options</label>
                    <label className="inline-flex items-center bg-gray-50 dark:bg-gray-700 p-3 rounded-lg border border-gray-300 dark:border-gray-600">
                      <input 
                        type="checkbox" 
                        checked={includeAspects} 
                        onChange={(e) => setIncludeAspects(e.target.checked)} 
                        className="form-checkbox h-5 w-5 text-indigo-600 rounded focus:ring-indigo-500" 
                      />
                      <span className="ml-3 text-sm text-gray-700 dark:text-gray-200">Include aspect-based analysis breakdown</span>
                    </label>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={isAnalyzing}
                  className={`w-full flex items-center justify-center py-3 px-4 border border-transparent rounded-lg shadow-lg text-base font-medium text-white 
                    transition-all duration-300
                    ${isAnalyzing 
                      ? "bg-gray-400 cursor-not-allowed" 
                      : "bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-indigo-500 hover:shadow-xl"
                    }`}
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 className="h-5 w-5 mr-3 animate-spin" />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      {mode === 'bias' ? 'Detect Bias' : 'Classify Text'}
                      <ArrowRight className="h-5 w-5 ml-3" />
                    </>
                  )}
                </button>
              </form>
            </div>
            
            <div ref={resultsRef} className="space-y-10">
              {/* Progress Bar for "All Models" */}
              {mode === 'classification' && modelType === "all" && inProgressModels.length > 0 && (
                <div className="bg-white dark:bg-gray-800 shadow-xl rounded-2xl p-6">
                  <div className="flex justify-between items-center mb-2">
                    <p className="text-sm font-medium text-gray-700 dark:text-gray-200">
                      Analysis in progress: {completedModels} of {totalModels} models completed
                    </p>
                    <p className="text-sm font-medium text-blue-600 dark:text-blue-400">
                      {progressPercent.toFixed(0)}%
                    </p>
                  </div>
                  <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2.5">
                    <div
                      className="h-2.5 rounded-full transition-all duration-500"
                      style={{
                        width: `${progressPercent}%`,
                        background: "linear-gradient(to right, #3b82f6, #06b6d4)",
                      }}
                    ></div>
                  </div>
                </div>
              )}

              {/* Error Display */}
              {error && (
                <div className="mb-6 p-4 bg-red-100 dark:bg-red-900/50 border-l-4 border-red-500 rounded-lg shadow-md">
                  <div className="flex items-center">
                    <AlertTriangle className="h-5 w-5 text-red-600 dark:text-red-400 mr-3" />
                    <div>
                      <h3 className="text-sm font-medium text-red-800 dark:text-red-200">Error Occurred</h3>
                      <div className="mt-1 text-sm text-red-700 dark:text-red-300">{error}</div>
                    </div>
                  </div>
                </div>
              )}

              {/* Bias Results */}
              {mode === 'bias' && biasResult && (
                <div className="bg-white dark:bg-gray-800 shadow-2xl rounded-2xl p-6 md:p-8 space-y-6">
                  <h3 className="flex items-center text-2xl font-bold text-gray-800 dark:text-gray-100">
                    <Brain className="h-7 w-7 mr-3 text-indigo-500" />
                    Bias Analysis Result
                  </h3>
                  
                  <div className={`flex items-center gap-4 p-4 rounded-lg ${
                    biasResult.prediction === 'Biased' 
                    ? 'bg-red-100 dark:bg-red-900/50' 
                    : 'bg-green-100 dark:bg-green-900/50'
                  }`}>
                    {biasResult.prediction === 'Biased' ? (
                      <AlertTriangle className="h-10 w-10 text-red-600" />
                    ) : (
                      <CheckCircle className="h-10 w-10 text-green-600" />
                    )}
                    <div>
                      <p className="text-sm text-gray-500 dark:text-gray-400">Prediction</p>
                      <p className={`text-2xl font-bold ${
                        biasResult.prediction === 'Biased' ? 'text-red-700 dark:text-red-300' : 'text-green-700 dark:text-green-300'
                      }`}>{biasResult.prediction}</p>
                    </div>
                    <div className="ml-auto text-right">
                      <p className="text-sm text-gray-500 dark:text-gray-400">Confidence</p>
                      <p className="text-2xl font-bold text-gray-800 dark:text-gray-100">
                        {(biasResult.confidence * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>

                  {biasResult.probabilities && (
                    <div>
                      <h4 className="text-sm font-medium text-gray-600 dark:text-gray-400 mb-3">Probability Distribution</h4>
                      <div className="space-y-3">
                        {typeof biasResult.probabilities === 'object' && !Array.isArray(biasResult.probabilities) ? (
                          // Handle dict format with bias labels as keys
                          Object.entries(biasResult.probabilities).map(([label, value]) => (
                            <ProbabilityBar 
                              key={label} 
                              label={label} 
                              value={value as number} 
                              color={label === 'Neutral' ? 'bg-green-500' : label === 'Slightly Biased' ? 'bg-yellow-500' : 'bg-red-500'} 
                            />
                          ))
                        ) : (
                          // Handle array format (fallback)
                          <>
                            <ProbabilityBar label="Neutral" value={biasResult.probabilities[0]} color="bg-green-500" />
                            <ProbabilityBar label="Slightly Biased" value={biasResult.probabilities[1]} color="bg-yellow-500" />
                            <ProbabilityBar label="Highly Biased" value={biasResult.probabilities[2]} color="bg-red-500" />
                          </>
                        )}
                      </div>
                    </div>
                  )}

                  {includeAspects && biasResult.aspect_prediction && (
                    <div className="pt-6 border-t border-gray-200 dark:border-gray-700">
                      <h4 className="text-lg font-semibold text-gray-700 dark:text-gray-200 mb-3">Aspect-Based Analysis</h4>
                      <p className="text-sm text-gray-600 dark:text-gray-300 mb-4">
                        Prediction: <span className="font-medium">{biasResult.aspect_prediction}</span> ({(biasResult.aspect_confidence * 100).toFixed(2)}%)
                      </p>
                      <div className="space-y-3">
                        {biasResult.aspect_probabilities && Object.entries(biasResult.aspect_probabilities).map(([k, v]) => (
                          <ProbabilityBar key={k} label={k} value={v} />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Classification Results */}
              {mode === 'classification' && Object.keys(results).length > 0 && (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                  {modelType === "all"
                    ? modelOptions.map((m) => {
                        const res = results[m.label];
                        const isPending = inProgressModels.includes(m.label);
                        const isNew = justCompleted.includes(m.label);
                        return (
                          <ClassificationCard
                            key={m.label}
                            modelLabel={m.label}
                            res={res}
                            isPending={isPending}
                            isNew={isNew}
                          />
                        );
                      })
                    : Object.entries(results).map(([modelLabel, res]) => (
                        <ClassificationCard
                          key={modelLabel}
                          modelLabel={modelLabel}
                          res={res}
                          isPending={false}
                          isNew={false}
                        />
                      ))}
                </div>
              )}
            </div>
          </div>
          
          {/* --- SIDEBAR AREA (RIGHT) --- */}
          {/* This container holds the conditional sidebar */}
          <div className="w-80">
            {mode === 'classification' ? (
              // Classification Sidebar
              <div className="hidden lg:block bg-white dark:bg-gray-800 rounded-2xl p-6 shadow-xl h-fit sticky top-80">
                <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-200 mb-4 flex items-center">
                  <Search className="h-5 w-5 mr-2" />
                  Classification Categories
                </h3>
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-4">Our AI can classify text into 21 different categories:</p>
                <div className="flex flex-wrap gap-2 max-h-96 overflow-y-auto">
                  {classificationCategories.map((category) => (
                    <div 
                      key={category} 
                      className="px-3 py-1 text-xs font-semibold bg-blue-50 dark:bg-blue-900/50 text-blue-700 dark:text-blue-200 rounded-full"
                    >
                      {category}
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              // Bias Sidebar
              <div className="hidden lg:block bg-white dark:bg-gray-800 rounded-2xl p-6 shadow-xl h-fit sticky top-80">
                <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-200 mb-4 flex items-center">
                  <AlertTriangle className="h-5 w-5 mr-2" />
                  Bias Aspect Groups
                </h3>
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-4">Bias detection looks for subtle bias across several key aspects:</p>
                <div className="flex flex-wrap gap-2 max-h-96 overflow-y-auto">
                  {biasAspectGroups.map((group) => (
                    <div 
                      key={group} 
                      className="px-3 py-1 text-xs font-semibold bg-blue-50 dark:bg-blue-900/50 text-blue-700 dark:text-blue-200 rounded-full"
                    >
                      {group}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}