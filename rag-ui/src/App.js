// App.js (React Frontend)

import React, { useState } from "react";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [answers, setAnswers] = useState({});
  const [selectedPdf, setSelectedPdf] = useState("");
  const [loading, setLoading] = useState(false);
  const [strictMode, setStrictMode] = useState(true);
  
  const handleAsk = async () => {
    if (!question.trim()) return;
    setLoading(true);
    setAnswers({});
    try {
      const res = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, strict_mode: strictMode }),
      });
      const data = await res.json();
      setAnswers(data);
      setSelectedPdf(Object.keys(data)[0]);

    } catch (error) {
      console.error("Error fetching answer:", error);
    }
    setLoading(false);
  };

  return (
    <div className="container">
      <h1>📄CLASSIC RAG</h1>
      <input
        type="text"
        value={question}
        placeholder="ASK YOUR QUESTIONS."
        onChange={(e) => setQuestion(e.target.value)}
      />
      <div className="options">
        <label>
          <input
            type="Checkbox"
            checked={strictMode}
            onChange={() => setStrictMode(!strictMode)}
          />
          Strict Mode (disable hallucination)
        </label>
      </div>
      <button onClick={handleAsk} disabled={loading}>
        {loading ? "Thinking..." : "Ask"}
      </button>

      {Object.keys(answers).length > 0 && (
        <div className="results">
          <label>Select PDF:</label>
          <select
            value={selectedPdf}
            onChange={(e) => setSelectedPdf(e.target.value)}
          >
            <option value="__ALL__">All PDFs</option>
            {(Object.keys(answers ?? {})).map((pdfName) => (
              <option key={pdfName} value={pdfName}>
                {pdfName}
              </option>
            ))}
          </select>

          <div className="answer-box">
            <h3>
              Answer from:
              {selectedPdf === "__ALL__" ? " All PDFs" : ` ${selectedPdf}`}
            </h3>
            {selectedPdf === "__ALL__"
              ? Object.entries(answers ?? {}).map(([pdf, ans]) => (
                  <div key={pdf}>
                    <strong>{pdf}:</strong>
                    <p>{ans}</p>
                    <hr />
                  </div>
                ))
              : <p>{answers[selectedPdf]}</p>}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
