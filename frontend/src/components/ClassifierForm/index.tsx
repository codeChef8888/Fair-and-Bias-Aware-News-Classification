
"use client";

import { useState, useEffect } from "react";
import { ClassificationResponse } from "@/types";
import { classifyText } from "@/services/api";

// Category color mapping
const categoryColors: Record<string, string> = {
  Politics: "bg-red-100 text-red-800",
  Business: "bg-green-100 text-green-800",
  Sports: "bg-yellow-100 text-yellow-800",
  Tech: "bg-blue-100 text-blue-800",
  Entertainment: "bg-purple-100 text-purple-800",
  Health: "bg-teal-100 text-teal-800",
};

export default function ClassifierForm() {
  const [text, setText] = useState("");
  const [modelType, setModelType] = useState("sklearn_naive_bayes");
  const [results, setResults] = useState<Record<string, ClassificationResponse>>({});
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inProgressModels, setInProgressModels] = useState<string[]>([]);
  const [justCompleted, setJustCompleted] = useState<string[]>([]);

  const modelOptions = [
    { value: "scratch_naive_bayes", label: "Naive Bayes (Scratch)" },
    { value: "sklearn_naive_bayes", label: "Naive Bayes (Sklearn)" },
    { value: "logistic_regression", label: "Logistic Regression (Scratch)" },
    { value: "logistic_regression_sklearn", label: "Logistic Regression (Sklearn)" },
    { value: "svm_linear", label: "SVM Linear (Scratch)" },
    { value: "svm_linear_sklearn", label: "SVM Linear (Sklearn)" },
    { value: "lstm_custom", label: "LSTM (Custom)" },
  ];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResults({});
    setInProgressModels([]);
    setJustCompleted([]);
    setIsLoading(true);

    try {
      if (modelType === "all") {
        setInProgressModels(modelOptions.map((m) => m.label));
        setIsLoading(false);

        for (const m of modelOptions) {
          classifyText({ text, model_type: m.value })
            .then((res) => {
              setResults((prev) => ({ ...prev, [m.label]: res }));
              setInProgressModels((prev) => prev.filter((name) => name !== m.label));
              setJustCompleted((prev) => [...prev, m.label]);
              setTimeout(() => {
                setJustCompleted((prev) => prev.filter((name) => name !== m.label));
              }, 1000); // Highlight for 1s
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
        setResults({ [modelType]: response });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Classification failed");
    } finally {
      setIsLoading(false);
    }
  };

  const totalModels = modelOptions.length;
  const completedModels = totalModels - inProgressModels.length;
  const progressPercent = (completedModels / totalModels) * 100;

  return (
    <div className="max-w-3xl mx-auto p-4">
      {/* Form */}
      <div className="bg-white dark:bg-gray-800 shadow-md rounded-lg p-6 mb-6">
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="text" className="block text-sm font-medium text-gray-700 dark:text-gray-200 mb-2">
              Enter text to classify
            </label>
            <textarea
              id="text"
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="w-full px-4 py-3 text-gray-900 dark:text-gray-100 border border-gray-300 dark:border-gray-600 rounded-md shadow-sm 
                focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 placeholder-gray-500 text-base"
              rows={4}
              placeholder="Enter your text here..."
              required
            />
          </div>

          <div>
            <label htmlFor="model" className="block text-sm font-medium text-gray-700 dark:text-gray-200 mb-2">
              Select Model
            </label>
            <select
              id="model"
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
              className="w-full px-4 py-3 text-gray-900 dark:text-gray-100 border border-gray-300 dark:border-gray-600 rounded-md shadow-sm 
                focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 bg-white dark:bg-gray-700 text-base cursor-pointer"
            >
              {modelOptions.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
              <option value="all">🔍 Compare All Models</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={isLoading}
            className={`w-full py-2 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white 
              ${isLoading ? "bg-blue-400 cursor-not-allowed" : "bg-blue-600 hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500"}`}
          >
            {isLoading ? (
              <div className="flex items-center justify-center">
                <div className="animate-spin h-5 w-5 mr-3 border-2 border-white border-t-transparent rounded-full"></div>
                Classifying...
              </div>
            ) : (
              "Classify"
            )}
          </button>
        </form>
      </div>

      {/* Progress Bar */}
      {modelType === "all" && inProgressModels.length > 0 && (
        <div className="mb-6 bg-white dark:bg-gray-800 shadow-md rounded-lg p-4">
          <div className="flex justify-between items-center mb-2">
            <p className="text-sm font-medium text-gray-700 dark:text-gray-200">
              {completedModels} of {totalModels} models completed
            </p>
            <p className="text-sm font-medium text-blue-600 dark:text-blue-400">
              {progressPercent.toFixed(0)}%
            </p>
          </div>
          <div className="w-full bg-gray-100 dark:bg-gray-700 rounded-full h-2.5">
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
        <div className="mb-6 p-4 bg-red-50 dark:bg-red-900 border-l-4 border-red-500 rounded-md">
          <h3 className="text-sm font-medium text-red-800 dark:text-red-200">Error</h3>
          <div className="mt-1 text-sm text-red-700 dark:text-red-100">{error}</div>
        </div>
      )}

      {/* Results */}
      {Object.keys(results).length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {modelType === "all"
            ? modelOptions.map((m) => {
                const res = results[m.label];
                const isPending = inProgressModels.includes(m.label);
                const isNew = justCompleted.includes(m.label);
                return (
                  <div
                    key={m.label}
                    className={`border rounded-lg p-4 shadow-md transform transition-transform duration-300 ${
                      isNew ? "bg-blue-50 dark:bg-blue-900" : "bg-white dark:bg-gray-800"
                    } hover:scale-105`}
                  >
                    <h4 className="text-md font-semibold text-gray-800 dark:text-gray-200 mb-2">{m.label}</h4>
                    {isPending ? (
                      <div className="flex items-center text-blue-600 dark:text-blue-400">
                        <div className="animate-spin h-4 w-4 mr-2 border-2 border-blue-400 border-t-transparent rounded-full"></div>
                        Processing...
                      </div>
                    ) : res ? (
                      <>
                        <p className={`inline-block px-2 py-1 rounded-full text-xs font-semibold ${categoryColors[res.category] || "bg-gray-100 text-gray-800"}`}>
                          {res.category}
                        </p>
                        <p className="text-sm text-gray-500 mt-2">Confidence</p>
                        <div className="mt-1">
                          <div className="overflow-hidden h-2 text-xs flex rounded bg-gray-100 dark:bg-gray-700">
                            <div
                              style={{ width: `${res.confidence * 100}%` }}
                              className={`shadow-none flex flex-col text-center whitespace-nowrap text-white justify-center rounded ${
                                res.confidence > 0.8
                                  ? "bg-green-500"
                                  : res.confidence > 0.5
                                  ? "bg-yellow-400"
                                  : "bg-red-500"
                              }`}
                            ></div>
                          </div>
                          <p className="text-blue-700 dark:text-blue-400 font-semibold mt-1">
                            {(res.confidence * 100).toFixed(2)}%
                          </p>
                        </div>
                      </>
                    ) : (
                      <p className="text-gray-400 dark:text-gray-300 italic">Waiting...</p>
                    )}
                  </div>
                );
              })
            : Object.entries(results).map(([model, res]) => (
                <div key={model} className="border rounded-lg p-4 shadow-md bg-white dark:bg-gray-800 hover:scale-105 transform transition-transform duration-300">
                  <h4 className="text-md font-semibold text-gray-800 dark:text-gray-200 mb-2">{model}</h4>
                  <p className={`inline-block px-2 py-1 rounded-full text-xs font-semibold ${categoryColors[res.category] || "bg-gray-100 text-gray-800"}`}>
                    {res.category}
                  </p>
                  <p className="text-sm text-gray-500 dark:text-gray-300 mt-2">Confidence</p>
                  <div className="mt-1">
                    <div className="overflow-hidden h-2 text-xs flex rounded bg-gray-100 dark:bg-gray-700">
                      <div
                        style={{ width: `${res.confidence * 100}%` }}
                        className={`shadow-none flex flex-col text-center whitespace-nowrap text-white justify-center rounded ${
                          res.confidence > 0.8
                            ? "bg-green-500"
                            : res.confidence > 0.5
                            ? "bg-yellow-400"
                            : "bg-red-500"
                        }`}
                      ></div>
                    </div>
                    <p className="text-blue-700 dark:text-blue-400 font-semibold mt-1">
                      {(res.confidence * 100).toFixed(2)}%
                    </p>
                  </div>
                </div>
              ))}
        </div>
      )}
    </div>
  );
}
