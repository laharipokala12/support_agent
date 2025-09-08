import os
import json
from datetime import datetime
from dotenv import load_dotenv
import pandas as pd
import google.generativeai as genai
import gradio as gr
from urllib.parse import quote
import speech_recognition as sr
import subprocess

# ----------------- Setup -----------------
# Load environment variables from a .env file
load_dotenv()
# Get the API key from the environment variables
API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=API_KEY)

# Use the Gemini 2.5 Flash model for content generation
model = genai.GenerativeModel("gemini-2.5-flash")
HISTORY_FILE = "ticket_history.json"

# ----------------- History Helpers -----------------
def save_to_history(ticket, category, reply, actions, suggested_action_plan, feedback=None):
    """Saves the details of a classified ticket to a JSON history file."""
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ticket": ticket,
        "category": category,
        "reply": reply,
        "actions": actions,
        "suggested_action_plan": suggested_action_plan,
        "feedback": feedback,
    }
    history = load_history()
    history.append(entry)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

def load_history():
    """Loads the ticket history from the JSON file."""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                return []  # Empty list if file is corrupted
    return []

def export_history(fmt="json"):
    """Exports the ticket history to a file."""
    history = load_history()
    if not history:
        return "No history to export.", pd.DataFrame()
    
    df = pd.DataFrame(history)
    
    if fmt == "json":
        file_name = "ticket_history_export.json"
        with open(file_name, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=4)
        return f"Exported as {file_name}", df
        
    elif fmt == "csv":
        file_name = "ticket_history_export.csv"
        df.to_csv(file_name, index=False)
        return f"Exported as {file_name}", df
        
    return "Invalid format specified for export.", df

# ----------------- Ticket Actions & Styling -----------------
def suggest_actions(category):
    """Suggests the next steps based on the ticket category."""
    actions = {
        "Bug": "Log into bug tracker. Assign to dev team.",
        "Feature Request": "Add to product roadmap. Discuss in next sprint planning.",
        "Question": "Redirect to FAQ or assign to support staff.",
    }
    return actions.get(category, "Review manually.")

def category_color(category):
    """Maps a category to a color for display."""
    return {
        "Bug": "#e74c3c",  # A vibrant red
        "Feature Request": "#3498db",  # A bright blue
        "Question": "#2ecc71",  # A lively green
        "Unparsed": "#95a5a6",  # A soft gray
        "Error": "#7f8c8d"  # A dark gray
    }.get(category, "black")

# ----------------- File Processing -----------------
def read_file_content(file_path):
    """Reads the content of a file and returns it as a string."""
    if not file_path:
        return ""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {e}"

# ----------------- Ticket Classification -----------------
def classify_ticket(ticket, file_input):
    """Sends the ticket to the AI model for classification and reply generation."""
    full_ticket_text = ticket.strip()

    if file_input and file_input.name:
        file_content = read_file_content(file_input.name)
        if file_content.startswith("Error"):
            return file_content, "", "", "", pd.DataFrame(), "", ""
        full_ticket_text += "\n\n--- File Content ---\n" + file_content

    if not full_ticket_text:
        return "Please enter a ticket or upload a file.", "", "", "", pd.DataFrame(), "", ""

    # Prompt for category and reply
    classification_prompt = f"""Classify the following support ticket into one of:
- Bug
- Feature Request
- Question

Respond ONLY in JSON format with:
{{"category": "...", "reply": "..."}}

Ticket: "{full_ticket_text}"
"""
    # Prompt for suggested action plan
    action_plan_prompt = f"""Based on the following support ticket, provide a clear and concise action plan for a support agent.
The plan should be a bulleted list and include a maximum of 3 key steps.

Ticket: "{full_ticket_text}"
"""
    category = "Unparsed"
    reply = ""
    suggested_action_plan = "Could not generate action plan."

    try:
        # Generate classification and reply
        res_classification = model.generate_content(classification_prompt)
        raw_text_classification = res_classification.text or ""

        try:
            data = json.loads(raw_text_classification)
            category = data.get("category", "Unparsed")
            reply = data.get("reply", raw_text_classification)
        except json.JSONDecodeError:
            category = "Unparsed"
            reply = raw_text_classification
            
        # Generate suggested action plan
        res_action_plan = model.generate_content(action_plan_prompt)
        suggested_action_plan = res_action_plan.text or "Could not generate action plan."

    except Exception as e:
        category = "Error"
        reply = f"Error calling AI model: {e}"
        suggested_action_plan = "Error generating action plan."

    actions = suggest_actions(category)
    save_to_history(full_ticket_text, category, reply, actions, suggested_action_plan)

    colored_category = f"<span style='color:{category_color(category)}; font-weight:bold'>{category}</span>"
    history_df = pd.DataFrame(load_history())

    ticket_url = f"http://127.0.0.1:7860/?ticket={quote(full_ticket_text)}"

    return colored_category, reply, actions, suggested_action_plan, history_df, "", ticket_url

def clear_ui():
    """Clears all the output fields and input text area."""
    return "", "", "", "", pd.DataFrame(), "", None, ""

def save_feedback(rating, comment):
    """Saves user feedback to the history file."""
    history = load_history()
    if history:
        latest_entry = history[-1]
        latest_entry["feedback"] = {"rating": rating, "comment": comment}
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=4)
        return "Feedback saved successfully!"
    return "No ticket found to add feedback to."

# ----------------- Voice Command Feature -----------------
def transcribe_audio(audio):
    """Transcribes an audio file to text."""
    if audio is None:
        return "No audio detected."
    
    r = sr.Recognizer()
    try:
        audio_file = sr.AudioFile(audio)
        with audio_file as source:
            audio_data = r.record(source)
        text = r.recognize_google(audio_data)
        return text
    except sr.UnknownValueError:
        return "Could not understand audio."
    except sr.RequestError as e:
        return f"Could not request results from Google Speech Recognition service; {e}"
    except Exception as e:
        return f"An error occurred: {e}"

# ----------------- Gradio Interface -----------------
custom_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="zinc",
    neutral_hue="gray",
    font_mono="sans-serif",
).set(
    block_background_fill="#F4F7FC",
    block_border_width="0px",
    block_border_color="transparent",
    block_shadow="0 4px 12px rgba(0, 0, 0, 0.05)",
    shadow_spread="4px"
)
css = """
.gr-button.primary {
    background: var(--primary-gradient) !important;
    color: white !important;
    text-shadow: 0 2px 4px rgba(0,0,0,0.2) !important;
}

.gr-button.secondary {
    background: var(--glass-bg) !important;
    backdrop-filter: blur(10px) !important;
    border: 2px solid var(--glass-border) !important;
    color: #374151 !important;
}

.gr-button:hover {
    transform: translateY(-5px) scale(1.02) !important;
    box-shadow: var(--shadow-strong) !important;
}

.gr-button.secondary:hover {
    background: rgba(255, 255, 255, 0.4) !important;
    border-color: rgba(255, 255, 255, 0.3) !important;
}

/* Input and Textarea Styling */
.gr-textbox, .gr-text-input {
    background: rgba(255, 255, 255, 0.9) !important;
    backdrop-filter: blur(10px) !important;
    border: 2px solid rgba(226, 232, 240, 0.5) !important;
    border-radius: 16px !important;
    box-shadow: var(--shadow-soft) !important;
    transition: all 0.3s ease !important;
    font-size: 1em !important;
    padding: 16px !important;
}

.gr-textbox:focus, .gr-text-input:focus {
    border-color: rgba(102, 126, 234, 0.5) !important;
    box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1) !important;
    transform: translateY(-2px) !important;
}

/* Tab Styling */
.gr-tabs .gr-tab-nav {
    background: rgba(255, 255, 255, 0.3) !important;
    backdrop-filter: blur(20px) !important;
    border-radius: 20px !important;
    padding: 8px !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    margin-bottom: 30px !important;
}

.gr-tabs .gr-tab-nav button {
    background: transparent !important;
    border: none !important;
    border-radius: 16px !important;
    padding: 12px 24px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    color: rgba(100, 116, 139, 0.8) !important;
}

.gr-tabs .gr-tab-nav button.selected {
    background: var(--primary-gradient) !important;
    color: white !important;
    box-shadow: var(--shadow-medium) !important;
    transform: translateY(-2px) !important;
}

/* Group and Panel Styling */
.gr-group, .gr-panel {
    background: rgba(255, 255, 255, 0.4) !important;
    backdrop-filter: blur(15px) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 20px !important;
    padding: 25px !important;
    margin: 20px 0 !important;
    box-shadow: var(--shadow-soft) !important;
    transition: all 0.3s ease !important;
}

.gr-group:hover, .gr-panel:hover {
    transform: translateY(-3px) !important;
    box-shadow: var(--shadow-medium) !important;
}

/* Slider Styling */
.gr-slider input[type="range"] {
    background: var(--primary-gradient) !important;
    height: 8px !important;
    border-radius: 4px !important;
    outline: none !important;
}

.gr-slider input[type="range"]::-webkit-slider-thumb {
    background: white !important;
    border: 3px solid #667eea !important;
    height: 24px !important;
    width: 24px !important;
    border-radius: 50% !important;
    cursor: pointer !important;
    box-shadow: var(--shadow-soft) !important;
}

/* Dataframe Styling */
.gr-dataframe {
    border-radius: 16px !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-soft) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
}

.gr-dataframe table {
    background: rgba(255, 255, 255, 0.9) !important;
    backdrop-filter: blur(10px) !important;
}

.gr-dataframe th {
    background: var(--primary-gradient) !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 16px !important;
}

.gr-dataframe td {
    padding: 12px 16px !important;
    border-bottom: 1px solid rgba(226, 232, 240, 0.3) !important;
}

.gr-dataframe tr:hover {
    background: rgba(102, 126, 234, 0.05) !important;
}

/* Custom animations for specific elements */
.category-result {
    animation: slideInUp 0.6s ease-out !important;
}

.feedback-section {
    background: rgba(255, 255, 255, 0.3) !important;
    border-radius: 20px !important;
    padding: 30px !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    margin-top: 30px !important;
    backdrop-filter: blur(15px) !important;
}

/* Loading animation */
.loading {
    display: inline-block;
    width: 20px;
    height: 20px;
    border: 3px solid rgba(102, 126, 234, 0.3);
    border-radius: 50%;
    border-top-color: #667eea;
    animation: spin 1s linear infinite;
}

@keyframes spin {
    to {
        transform: rotate(360deg);
    }
}

/* Glassmorphism card effects */
.glass-card {
    background: rgba(255, 255, 255, 0.25) !important;
    backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37) !important;
    border-radius: 20px !important;
    transition: all 0.3s ease !important;
}

.glass-card:hover {
    transform: translateY(-5px) !important;
    box-shadow: 0 15px 45px rgba(31, 38, 135, 0.4) !important;
}

/* Success message styling */
.success-message {
    background: var(--success-gradient) !important;
    color: white !important;
    padding: 16px 24px !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    text-align: center !important;
    box-shadow: var(--shadow-medium) !important;
    animation: slideInUp 0.5s ease-out !important;
}

/* Responsive design */
@media (max-width: 768px) {
    .gradio-container {
        padding: 20px !important;
        margin: 10px !important;
    }
    
    h1 {
        font-size: 2.5em !important;
    }
    
    .gr-button {
        padding: 12px 20px !important;
        font-size: 0.9em !important;
    }
}

/* Hide Gradio footer */
.footer {
    display: none !important;
}

/* Custom scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb {
    background: var(--primary-gradient);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(102, 126, 234, 0.8);
}
"""

with gr.Blocks(
    title="✨ AI Support Ticket Classifier - Premium Edition",
    theme=custom_theme,
    css=css
) as demo:
    # Hero Header
    gr.Markdown("""
    # 🚀 AI Support Ticket Classifier
    ### Transform your support workflow with cutting-edge AI technology
    
    <div style="text-align: center; margin: 30px 0;">
        <div style="display: inline-block; padding: 8px 20px; background: rgba(102, 126, 234, 0.1); border-radius: 20px; border: 1px solid rgba(102, 126, 234, 0.2);">
            <span style="color: #667eea; font-weight: 600;">⚡ Powered by SparkSquad Team</span>
        </div>
    </div>
    """)
    
    with gr.Tabs() as main_tabs:
        with gr.TabItem("🎯 Smart Classifier", elem_classes=["glass-card"]):
            gr.Markdown("""
            <div style="text-align: center; margin-bottom: 30px;">
                <h2 style="color: #374151; font-weight: 600; margin-bottom: 10px;">Intelligent Ticket Analysis</h2>
                <p style="color: #6B7280; font-size: 1.1em;">Get instant AI-powered insights and automated responses for your support tickets</p>
            </div>
            """)
            
            with gr.Group(elem_classes=["glass-card"]):
                ticket_input = gr.Textbox(
                    label="📝 Support Ticket",
                    lines=6,
                    placeholder="Describe the issue you're facing... \n\nExample: The application crashes every time I try to save a document. This started happening after the latest update and is affecting my productivity.",
                    elem_classes=["ticket-input"]
                )
                
                with gr.Row():
                    # Voice command input
                    voice_input = gr.Audio(
                        sources=["microphone"], 
                        type="filepath", 
                        label="🎤 Use Voice Command"
                    )
                    transcribe_btn = gr.Button("Transcribe Voice", variant="secondary")

                # File upload component
                file_input = gr.File(
                    label="📂 Upload Ticket File (e.g., .txt)",
                    type="filepath",
                    file_types=[".txt", ".log", ".md"]
                )

                with gr.Row():
                    classify_btn = gr.Button(
                        "🔮 Analyze Ticket", 
                        variant="primary", 
                        size="lg",
                        elem_classes=["pulse-button"]
                    )
                    clear_btn = gr.Button(
                        "🗑 Clear All", 
                        variant="secondary", 
                        size="lg"
                    )

            # Results Section
            gr.Markdown("---")
            gr.Markdown("## 📊 Analysis Results")
            
            with gr.Row():
                with gr.Column(scale=1):
                    category_output = gr.HTML(
                        label="Category Classification",
                        elem_classes=["category-result"]
                    )
                with gr.Column(scale=2):
                    reply_output = gr.Textbox(
                        label="🤖 AI-Generated Response",
                        lines=8,
                        interactive=False,
                        elem_classes=["glass-card"]
                    )
            
            with gr.Row():
                actions_output = gr.Textbox(
                    label="⚡ Recommended Actions",
                    lines=3,
                    interactive=False,
                    elem_classes=["glass-card"]
                )
            
            suggested_action_plan_output = gr.Textbox(
                label="📋 Detailed Action Plan",
                lines=6,
                interactive=False,
                elem_classes=["glass-card"]
            )

            # Share Section
            gr.Markdown("---")
            gr.Markdown("## 🔗 Share & Collaborate")
            
            with gr.Group(elem_classes=["glass-card"]):
                with gr.Row():
                    copy_link_btn = gr.Button(
                        "📋 Copy Shareable Link", 
                        variant="secondary",
                        elem_classes=["share-btn"]
                    )
                    ticket_url_output = gr.Textbox(
                        label="Shareable URL",
                        interactive=False,
                        placeholder="Link will appear here after classification..."
                    )

            # Feedback Section
            gr.Markdown("---")
            with gr.Group(elem_classes=["feedback-section"]):
                gr.Markdown("""
                <div style="text-align: center;">
                    <h2 style="color: #374151; margin-bottom: 15px;">💬 Your Feedback Matters</h2>
                    <p style="color: #6B7280; margin-bottom: 25px;">Help us improve our AI by rating the accuracy and quality of the response</p>
                </div>
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        feedback_rating = gr.Slider(
                            minimum=1,
                            maximum=5,
                            step=1,
                            label="⭐ Rating (1-5 stars)",
                            value=5,
                            elem_classes=["rating-slider"]
                        )
                    with gr.Column(scale=2):
                        feedback_comment = gr.Textbox(
                            label="💭 Additional Comments (Optional)",
                            lines=3,
                            placeholder="Share your thoughts on the AI's performance, accuracy, or suggestions for improvement...",
                            elem_classes=["feedback-input"]
                        )
                
                with gr.Row():
                    feedback_btn = gr.Button(
                        "🚀 Submit Feedback",
                        variant="primary",
                        size="lg",
                        elem_classes=["feedback-submit"]
                    )
                    feedback_message = gr.Textbox(
                        interactive=False,
                        show_label=False,
                        elem_classes=["feedback-response"]
                    )

        with gr.TabItem("📈 Analytics Dashboard", elem_classes=["glass-card"]):
            gr.Markdown("""
            <div style="text-align: center; margin-bottom: 30px;">
                <h2 style="color: #374151; font-weight: 600; margin-bottom: 10px;">📊 Ticket History & Analytics</h2>
                <p style="color: #6B7280; font-size: 1.1em;">Review past classifications, track performance, and export your data</p>
            </div>
            """)
            
            with gr.Group(elem_classes=["glass-card"]):
                gr.Markdown("### 📋 Recent Ticket History")
                history_output = gr.Dataframe(
                    label="Processed Tickets",
                    interactive=False,
                    wrap=True,
                    elem_classes=["history-table"]
                )
            
            gr.Markdown("---")
            gr.Markdown("### 📤 Export Options")
            
            with gr.Group(elem_classes=["glass-card"]):
                gr.Markdown("Download your ticket history in your preferred format:")
                
                with gr.Row():
                    export_json_btn = gr.Button(
                        "📄 Export as JSON",
                        variant="secondary",
                        size="lg",
                        elem_classes=["export-btn"]
                    )
                    export_csv_btn = gr.Button(
                        "📊 Export as CSV",
                        variant="secondary",
                        size="lg",
                        elem_classes=["export-btn"]
                    )
                
                history_message = gr.Textbox(
                    label="Export Status",
                    interactive=False,
                    elem_classes=["export-status"]
                )

        with gr.TabItem("ℹ About & Help", elem_classes=["glass-card"]):
            gr.Markdown("""
            <div style="text-align: center; margin-bottom: 40px;">
                <h2 style="color: #374151; font-weight: 600; margin-bottom: 10px;">🚀 About This Application</h2>
                <p style="color: #6B7280; font-size: 1.1em;">Learn how to get the most out of our AI-powered support system</p>
            </div>
            """)
            
            with gr.Group(elem_classes=["glass-card"]):
                gr.Markdown("""
                ## 🎯 How It Works
                
                Our advanced AI system uses Google's Gemini 2.5 Flash model to:
                
                *🔍 Analyze & Classify*
                - Automatically categorizes tickets into Bug Reports, Feature Requests, or Questions
                - Uses natural language processing to understand context and intent
                
                *🤖 Generate Responses*
                - Creates professional, contextually appropriate responses
                - Maintains consistent tone and helpful guidance
                
                *📋 Action Planning*
                - Suggests specific next steps for support agents
                - Prioritizes tasks based on ticket category and urgency
                
                *📊 Track Performance*
                - Maintains detailed history of all processed tickets
                - Enables feedback collection for continuous improvement
                """)
            
            with gr.Group(elem_classes=["glass-card"]):
                gr.Markdown("""
                ## 💡 Pro Tips
                
                *For Best Results:*
                - ✅ Provide detailed descriptions of issues
                - ✅ Include steps to reproduce problems
                - ✅ Mention specific error messages or symptoms
                - ✅ Add context about when the issue started
                
                *Example of a Well-Written Ticket:*
                
                The mobile app crashes when I try to upload photos larger than 5MB. 
                This started happening after the latest update (v2.1.3). 
                I've tried restarting the app and clearing the cache, but the issue persists. 
                Error message: "Upload failed - file too large"
                
                """)
            
            with gr.Group(elem_classes=["glass-card"]):
                gr.Markdown("""
                ## 🛠 Technical Details
                
                *Powered By:*
                - 🧠 Google Gemini 2.5 Flash AI Model
                - ⚡ Gradio Web Interface
                - 🎨 Custom CSS with Glassmorphism Design
                - 📱 Responsive Design for All Devices
                
                *Features:*
                - Real-time ticket classification
                - Intelligent response generation
                - Comprehensive action planning
                - Historical data tracking
                - Multi-format data export
                - User feedback collection
                - **🎙 Voice Command Input**
                - **📄 File Upload Support**
                
                *Developed with ❤ by SparkSquad Team*
                """)

    # Event Handlers
    classify_btn.click(
        fn=classify_ticket,
        inputs=[ticket_input, file_input],
        outputs=[
            category_output,
            reply_output,
            actions_output,
            suggested_action_plan_output,
            history_output,
            ticket_input,
            ticket_url_output
        ]
    )
    
    clear_btn.click(
        fn=clear_ui,
        inputs=[],
        outputs=[
            category_output,
            reply_output,
            actions_output,
            suggested_action_plan_output,
            history_output,
            ticket_input,
            ticket_url_output,
            file_input
        ]
    )
    
    transcribe_btn.click(
        fn=transcribe_audio,
        inputs=[voice_input],
        outputs=[ticket_input]
    )

    export_json_btn.click(
        fn=lambda: export_history("json"),
        inputs=None,
        outputs=[history_message, history_output]
    )
    
    export_csv_btn.click(
        fn=lambda: export_history("csv"),
        inputs=None,
        outputs=[history_message, history_output]
    )

    feedback_btn.click(
        fn=save_feedback,
        inputs=[feedback_rating, feedback_comment],
        outputs=feedback_message
    )
    
    # JavaScript for enhanced interactions
    copy_link_btn.click(
        None,
        inputs=[ticket_url_output],
        outputs=None,
        js="""
            (url) => {
                if (url && url.trim()) {
                    navigator.clipboard.writeText(url).then(() => {
                        // Create beautiful notification
                        const notification = document.createElement('div');
                        notification.innerHTML = '✅ Link copied to clipboard!';
                        notification.style.cssText = `
                            position: fixed;
                            top: 20px;
                            right: 20px;
                            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                            color: white;
                            padding: 16px 24px;
                            border-radius: 12px;
                            font-weight: 600;
                            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
                            z-index: 10000;
                            animation: slideIn 0.5s ease-out;
                            backdrop-filter: blur(10px);
                            border: 1px solid rgba(255,255,255,0.2);
                        `;
                        
                        // Add keyframes if not already present
                        if (!document.querySelector('#slideInKeyframes')) {
                            const style = document.createElement('style');
                            style.id = 'slideInKeyframes';
                            style.textContent = `
                                @keyframes slideIn {
                                    from {
                                        opacity: 0;
                                        transform: translateX(100px);
                                    }
                                    to {
                                        opacity: 1;
                                        transform: translateX(0);
                                    }
                                }
                            `;
                            document.head.appendChild(style);
                        }
                        
                        document.body.appendChild(notification);
                        
                        setTimeout(() => {
                            notification.style.animation = 'slideIn 0.5s ease-out reverse';
                            setTimeout(() => {
                                document.body.removeChild(notification);
                            }, 500);
                        }, 3000);
                    }).catch(() => {
                        alert('Failed to copy URL to clipboard');
                    });
                } else {
                    alert('No URL to copy. Please classify a ticket first!');
                }
            }
        """
    )
    
    # Auto-refresh history on tab switch
    main_tabs.change(
        fn=lambda: pd.DataFrame(load_history()),
        inputs=[],
        outputs=[history_output]
    )

demo.launch()