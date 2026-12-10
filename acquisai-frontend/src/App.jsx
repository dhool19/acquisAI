import { useState, useEffect } from "react";
import "./App.css";

function App() {
  const [messages, setMessages] = useState([
    {
      sender: "bot",
      text: "Hi, I’m AcquisAI. How can I help today?",
      sources: [],
    },
  ]);

  const [input, setInput] = useState("");

  const [documents, setDocuments] = useState([]);
  const [activeDocumentId, setActiveDocumentId] = useState(null);
  const [isUploading, setIsUploading] = useState(false);

  useEffect(() => {
    fetch(`${import.meta.env.VITE_API_URL}/documents`)
      .then((res) => res.json())
      .then((data) => setDocuments(data))
      .catch((err) => console.error("Failed to load documents:", err));
  }, []);

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    setIsUploading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${import.meta.env.VITE_API_URL}/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();

      if (res.ok) {
        const docsRes = await fetch(`${import.meta.env.VITE_API_URL}/documents`);
        const docsData = await docsRes.json();
        setDocuments(docsData);
        setActiveDocumentId(data.document_id);

        setMessages((prev) => [
          ...prev,
          {
            sender: "bot",
            text: `Successfully uploaded "${file.name}". You can now ask questions about it.`,
            sources: [],
          },
        ]);
      } else {
        alert(`Upload failed: ${data.detail || "Unknown error"}`);
      }
    } catch (err) {
      alert("Error uploading file.");
    } finally {
      setIsUploading(false);
    }
  };

  const sendMessage = async () => {
    if (!input.trim()) return;

    const currentInput = input;

    setMessages((prev) => [
      ...prev,
      {
        sender: "user",
        text: currentInput,
        sources: [],
      },
    ]);

    setInput("");

    try {
      const res = await fetch(`${import.meta.env.VITE_API_URL}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },

        body: JSON.stringify({
          question: currentInput,
          document_id: activeDocumentId
        }),
      });

      const data = await res.json();
      console.log("Backend response:", data);

      if (data.needs_clarification) {
        setMessages((prev) => [
          ...prev,
          {
            sender: "bot",
            text: data.answer,
            sources: [],
            options: data.options || [],
          },
        ]);
        return;
      }

      setMessages((prev) => [
        ...prev,
        {
          sender: "bot",
          text: data.answer || "No answer returned.",
          sources: data.sources || [],
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          sender: "bot",
          text: "Error connecting to server.",
          sources: [],
        },
      ]);
    }
  };

  return (
    <main className="app">
      <header className="header">
        <div className="brand">AcquisAI</div>

        <div style={{ display: "flex", gap: "10px", alignItems: "center" }}>
          <select
            value={activeDocumentId || ""}
            onChange={(e) => setActiveDocumentId(e.target.value || null)}
          >
            <option value="">Built-in EU Treaties (Default)</option>
            {documents.map((doc) => (
              <option key={doc.document_id} value={doc.document_id}>
                {doc.file_name}
              </option>
            ))}
          </select>

          <label className={`upload-label ${isUploading ? "uploading" : ""}`}>
            {isUploading ? "Uploading..." : "Upload PDF"}
            <input
              type="file"
              accept=".pdf"
              onChange={handleFileUpload}
              style={{ display: "none" }}
              disabled={isUploading}
            />
          </label>
        </div>
      </header>

      <section className="chat">
        <div className="intro">
          <h1>Your EU Treaty Intelligence Assistant</h1>
          <p>Ask questions across treaties, protocols, and legal provisions.</p>
        </div>

        <div className="messages">
          {messages.map((msg, index) => (
            <div key={index} className={`message ${msg.sender}`}>
              <div className="bubble">{msg.text}</div>

              {msg.options && msg.options.length > 0 && (
                <div className="clarification-options">
                  {msg.options.map((opt, i) => (
                    <button
                      key={i}
                      className="clarification-btn"
                      onClick={() => {
                        setActiveDocumentId(opt.document_id);
                      }}
                    >
                      {opt.document_id} {opt.protocol_number ? `(Protocol ${opt.protocol_number})` : ""} - Article {opt.article_number}
                    </button>
                  ))}
                </div>
              )}

              {msg.sources && msg.sources.length > 0 && (
                <div className="sources">
                  {msg.sources.map((s, i) => (
                    <div key={s.source_id ?? i} className="source-card">
                      <div className="file">
                        {s.source_id && <strong>[{s.source_id}] </strong>}
                        {s.file_name}
                      </div>
                      <div className="pages">
                        {Array.isArray(s.pages) && s.pages.length > 0 ? (
                          <>
                            {s.pages.length === 1 ? "PDF page" : "PDF pages"}: {s.pages.join(", ")}
                          </>
                        ) : (
                          "No page info"
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      <div className="composer">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && sendMessage()}
          placeholder="Message AcquisAI..."
        />
        <button onClick={sendMessage}>↑</button>
      </div>
    </main>
  );
}

export default App;