
import { GoogleGenAI } from "@google/genai";

// Initialize the GoogleGenAI client with the API key from environment variables.
// The key must be used directly from process.env.API_KEY.
const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

export const getAIHelp = async (code: string, error?: string) => {
  // Use gemini-3-pro-preview for complex coding tasks.
  const model = 'gemini-3-pro-preview';
  
  const prompt = error 
    ? `Il seguente codice Python sta producendo un errore:
      
      Codice:
      \`\`\`python
      ${code}
      \`\`\`
      
      Errore:
      ${error}
      
      Per favore, spiega perché l'errore si verifica e suggerisci una correzione.`
    : `Analizza questo codice Python e suggerisci eventuali miglioramenti o spiega cosa fa:
      
      Codice:
      \`\`\`python
      ${code}
      \`\`\``;

  // Use ai.models.generateContent to query GenAI with both the model name and prompt.
  const response = await ai.models.generateContent({
    model,
    contents: prompt,
    config: {
      systemInstruction: "Sei un esperto sviluppatore Python senior che aiuta uno studente. Rispondi sempre in italiano, in modo chiaro e conciso. Usa Markdown per la formattazione.",
    },
  });

  // Directly access the .text property of GenerateContentResponse.
  return response.text;
};
