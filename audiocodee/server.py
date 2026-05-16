import os
import shutil
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from audio_analyzer import fullidentifier
from Analysis import Analyzer
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

UPLOAD_FOLDER = 'temp_uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Supabase setup for history route
supabase_url = os.environ.get("SUPABASE_URL")
supabase_key = os.environ.get("SUPABASE_KEY")
supabase: Client = None
if supabase_url and supabase_key:
    supabase = create_client(supabase_url, supabase_key)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_audio():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        try:
            # 1. Audio Analysis
            print(f"Starting audio analysis for {filename}...")
            audio_engine = fullidentifier(filepath)
            
            audio_info = audio_engine.Identify_Audio_Duration()
            key = audio_engine.chromo()
            lyrics = audio_engine.audio_to_Text(model_size="tiny")
            
            # 2. Lyrics Analysis
            print("Starting lyrics analysis...")
            text_engine = Analyzer(lyrics)
            text_engine.tokenization()
            sentiment = text_engine.sentimental_analysis()
            
            text_engine.loading_training_data()
            genre = text_engine.predict(audio_info['tempo'])
            
            # 3. Log to Supabase
            print("logging information to supabase")
            text_engine.log_new_information(filename, audio_info['tempo'], genre)

            
            return jsonify({
                "filename": filename,
                "tempo": audio_info['tempo'],
                "duration": f"{audio_info['duration']:.2f}",
                "key": key,
                "lyrics": lyrics,
                "tokens": text_engine.lematized_text,
                "sentiment": sentiment,
                "genre": genre
            })
            
        except Exception as e:
            print(f"Analysis failed: {e}")
            return jsonify({"error": str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    if not supabase:
        return jsonify({"error": "Supabase not configured"}), 500
    try:
        response = supabase.table('analysis_history').select("*").order('Date', desc=True).limit(20).execute()
        return jsonify(response.data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3000, debug=True)