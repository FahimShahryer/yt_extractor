import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
import pandas as pd
import re
import json
import time
from datetime import datetime
import io
import os

# Configure page
st.set_page_config(
    page_title="YouTube Transcript Analyzer",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Gemini client only if API key is provided
@st.cache_resource
def get_gemini_client(api_key):
    """Initialize Gemini client with provided API key"""
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
        os.environ['GEMINI_API_KEY'] = api_key
        return genai.Client(), types
    except ImportError:
        st.error("Google GenAI library not installed. Please install it to use AI features.")
        return None, None
    except Exception as e:
        st.error(f"Error initializing Gemini client: {str(e)}")
        return None, None

def normalize_transcript_data(transcript_data):
    """Convert transcript data to consistent dictionary format"""
    if not transcript_data:
        return []
    
    normalized_data = []
    for entry in transcript_data:
        if hasattr(entry, 'text'):
            # FetchedTranscriptSnippet object format
            normalized_data.append({
                'text': entry.text,
                'start': entry.start,
                'duration': entry.duration
            })
        elif isinstance(entry, dict):
            # Dictionary format (legacy)
            normalized_data.append({
                'text': entry.get('text', ''),
                'start': entry.get('start', 0),
                'duration': entry.get('duration', 0)
            })
    return normalized_data

def extract_video_id(url_or_id):
    """Extract video ID from YouTube URL or return ID if already provided"""
    if 'youtube.com' in url_or_id or 'youtu.be' in url_or_id:
        # Handle different YouTube URL formats
        patterns = [
            r'(?:v=|\/)([0-9A-Za-z_-]{11}).*',
            r'youtu\.be\/([0-9A-Za-z_-]{11})',
            r'embed\/([0-9A-Za-z_-]{11})',
            r'watch\?v=([0-9A-Za-z_-]{11})'
        ]
        for pattern in patterns:
            match = re.search(pattern, url_or_id)
            if match:
                return match.group(1)
    elif len(url_or_id) == 11:
        return url_or_id
    return None

def get_transcript(video_id, languages=['en']):
    """Fetch transcript for a YouTube video"""
    try:
        # Method 1: Try the simple static method first
        try:
            transcript_data = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
            normalized_data = normalize_transcript_data(transcript_data)
            return normalized_data, languages[0], False  # Assume manual for simple method
        except Exception as e1:
            st.info(f"Simple method failed: {str(e1)[:100]}... Trying advanced method...")
            
            # Method 2: Try the instance method
            try:
                ytt_api = YouTubeTranscriptApi()
                transcript_list = ytt_api.list(video_id)
                
                # Try to get transcript in preferred language
                for lang in languages:
                    try:
                        transcript = transcript_list.find_transcript([lang])
                        transcript_data = transcript.fetch()
                        normalized_data = normalize_transcript_data(transcript_data)
                        return normalized_data, transcript.language, transcript.is_generated
                    except:
                        continue
                        
                # If no preferred language found, get the first available
                available_transcripts = list(transcript_list)
                if available_transcripts:
                    transcript = available_transcripts[0]
                    transcript_data = transcript.fetch()
                    normalized_data = normalize_transcript_data(transcript_data)
                    return normalized_data, transcript.language, transcript.is_generated
                else:
                    st.error("No transcripts available for this video")
                    return None, None, None
                    
            except Exception as e2:
                st.info(f"Instance method failed: {str(e2)[:100]}... Trying static list method...")
                
                # Method 3: Try static list_transcripts method
                try:
                    transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
                    
                    # Try to get transcript in preferred language
                    for lang in languages:
                        try:
                            transcript = transcript_list.find_transcript([lang])
                            transcript_data = transcript.fetch()
                            normalized_data = normalize_transcript_data(transcript_data)
                            return normalized_data, transcript.language, transcript.is_generated
                        except:
                            continue
                            
                    # If no preferred language found, get the first available
                    available_transcripts = list(transcript_list)
                    if available_transcripts:
                        transcript = available_transcripts[0]
                        transcript_data = transcript.fetch()
                        normalized_data = normalize_transcript_data(transcript_data)
                        return normalized_data, transcript.language, transcript.is_generated
                    else:
                        st.error("No transcripts available for this video")
                        return None, None, None
                        
                except Exception as e3:
                    st.error(f"All methods failed. Final error: {str(e3)}")
                    st.info("This video might not have transcripts available, or there might be an API issue.")
                    return None, None, None
        
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
        return None, None, None

def get_all_available_transcripts(video_id):
    """Get all available transcripts for a video"""
    try:
        # Try instance method first
        try:
            ytt_api = YouTubeTranscriptApi()
            transcript_list = ytt_api.list(video_id)
        except:
            # Fallback to static method
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        
        transcripts_info = []
        
        for transcript in transcript_list:
            transcripts_info.append({
                'language': transcript.language,
                'language_code': transcript.language_code,
                'is_generated': transcript.is_generated,
                'is_translatable': transcript.is_translatable
            })
        
        return transcripts_info
    except Exception as e:
        st.error(f"Error listing transcripts: {str(e)}")
        return []

def format_transcript_text(transcript_data):
    """Convert transcript data to readable text"""
    if not transcript_data:
        return ""
    
    text = ""
    for entry in transcript_data:
        text += entry['text'] + " "
    return text.strip()

def format_timestamp(seconds):
    """Convert seconds to MM:SS format"""
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes:02d}:{seconds:02d}"

def call_gemini(prompt, text, enable_thinking=False):
    """Call Gemini API for text analysis using session state"""
    if not st.session_state.gemini_client or not st.session_state.types_module:
        return "❌ Gemini API not available. Please provide a valid API key to use AI features."
    
    try:
        full_prompt = f"{prompt}\n\nText to analyze:\n{text}"
        
        # Configure thinking based on user preference
        thinking_budget = 1000 if enable_thinking else 0
        
        response = st.session_state.gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=full_prompt,
            config=st.session_state.types_module.GenerateContentConfig(
                thinking_config=st.session_state.types_module.ThinkingConfig(thinking_budget=thinking_budget)
            )
        )
        return response.text
    except Exception as e:
        return f"Error calling Gemini API: {str(e)}"

def custom_text_formatter(transcript_data):
    """Custom text formatter for normalized transcript data"""
    if not transcript_data:
        return ""
    
    text_lines = []
    for entry in transcript_data:
        text_lines.append(entry['text'])
    
    return "\n".join(text_lines)

def custom_json_formatter(transcript_data, indent=2):
    """Custom JSON formatter for normalized transcript data"""
    if not transcript_data:
        return "[]"
    
    return json.dumps(transcript_data, indent=indent, ensure_ascii=False)

def custom_srt_formatter(transcript_data):
    """Custom SRT formatter for normalized transcript data"""
    if not transcript_data:
        return ""
    
    srt_content = []
    
    for i, entry in enumerate(transcript_data, 1):
        start_time = entry['start']
        end_time = start_time + entry['duration']
        
        # Convert seconds to SRT time format (HH:MM:SS,mmm)
        def seconds_to_srt_time(seconds):
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            millisecs = int((seconds % 1) * 1000)
            return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"
        
        start_srt = seconds_to_srt_time(start_time)
        end_srt = seconds_to_srt_time(end_time)
        
        srt_entry = f"{i}\n{start_srt} --> {end_srt}\n{entry['text']}\n"
        srt_content.append(srt_entry)
    
    return "\n".join(srt_content)

def custom_csv_formatter(transcript_data):
    """Custom CSV formatter for normalized transcript data"""
    if not transcript_data:
        return "start_time,duration,text,timestamp\n"
    
    df = pd.DataFrame([
        {
            'start_time': entry['start'],
            'duration': entry['duration'],
            'text': entry['text'],
            'timestamp': format_timestamp(entry['start'])
        }
        for entry in transcript_data
    ])
    return df.to_csv(index=False)

def search_transcript(transcript_data, query):
    """Search for specific text in transcript"""
    results = []
    query_lower = query.lower()
    
    for entry in transcript_data:
        if query_lower in entry['text'].lower():
            results.append({
                'text': entry['text'],
                'start': entry['start'],
                'timestamp': format_timestamp(entry['start'])
            })
    return results

# Initialize session state
if 'transcript_data' not in st.session_state:
    st.session_state.transcript_data = None
if 'available_transcripts' not in st.session_state:
    st.session_state.available_transcripts = []
if 'show_transcript_list' not in st.session_state:
    st.session_state.show_transcript_list = False
if 'language' not in st.session_state:
    st.session_state.language = None
if 'is_generated' not in st.session_state:
    st.session_state.is_generated = None
if 'video_id' not in st.session_state:
    st.session_state.video_id = None
if 'gemini_api_key' not in st.session_state:
    st.session_state.gemini_api_key = None
if 'gemini_client' not in st.session_state:
    st.session_state.gemini_client = None
if 'types_module' not in st.session_state:
    st.session_state.types_module = None

# Streamlit UI
st.title("📹 YouTube Transcript Analyzer with AI")
st.markdown("Powered by YouTube Transcript API & Google Gemini 2.5 Flash")

# Sidebar
with st.sidebar:
    st.header("🔑 API Configuration")
    
    # Check if API key is already stored in session
    if st.session_state.gemini_api_key:
        # API key is already stored
        masked_key = st.session_state.gemini_api_key[:8] + "..." + st.session_state.gemini_api_key[-4:]
        st.success(f"✅ API Key stored: {masked_key}")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Change Key"):
                # Clear stored API key to allow new input
                st.session_state.gemini_api_key = None
                st.session_state.gemini_client = None
                st.session_state.types_module = None
                st.rerun()
        
        with col2:
            if st.button("🗑️ Remove Key"):
                # Clear stored API key
                st.session_state.gemini_api_key = None
                st.session_state.gemini_client = None
                st.session_state.types_module = None
                st.success("API key removed!")
                st.rerun()
        
        # Use stored API key
        gemini_api_key = st.session_state.gemini_api_key
        
        # Initialize clients if not already done
        if not st.session_state.gemini_client:
            st.session_state.gemini_client, st.session_state.types_module = get_gemini_client(gemini_api_key)
        
        gemini_client = st.session_state.gemini_client
        types_module = st.session_state.types_module
        ai_available = gemini_client is not None
        
    else:
        # No API key stored, show input field
        gemini_api_key = st.text_input(
            "Enter your Gemini API Key:",
            type="password",
            placeholder="AIzaSy...",
            help="Get your free API key from Google AI Studio: https://ai.google.dev/"
        )
        
        if gemini_api_key:
            # Store the API key in session state
            st.session_state.gemini_api_key = gemini_api_key
            
            # Initialize Gemini client
            with st.spinner("Initializing AI features..."):
                gemini_client, types_module = get_gemini_client(gemini_api_key)
                st.session_state.gemini_client = gemini_client
                st.session_state.types_module = types_module
            
            if gemini_client:
                st.success("✅ API Key saved - AI features enabled!")
                ai_available = True
                st.rerun()  # Refresh to show the new state
            else:
                st.error("❌ Invalid API key or initialization failed")
                ai_available = False
        else:
            st.info("ℹ️ No API key - Only transcript features available")
            gemini_client, types_module = None, None
            ai_available = False
    
    # Show link to get API key (only if no key is stored)
    if not st.session_state.gemini_api_key:
        st.markdown("""
        **Don't have an API key?**
        
        1. Visit [Google AI Studio](https://ai.google.dev/)
        2. Sign in with Google account
        3. Create a new API key
        4. Copy and paste it above
        
        **It's FREE!** ✨
        """)
    
    st.header("⚙️ Settings")
    
    # Language selection
    languages = st.multiselect(
        "Preferred Languages",
        options=['en', 'es', 'fr', 'de', 'it', 'pt', 'ru', 'ja', 'ko', 'zh'],
        default=['en'],
        help="Languages to try in order of preference"
    )
    
    # Feature selection
    st.header("🔧 Features")
    show_search = st.checkbox("Search Transcript", value=True)
    
    # AI features (only show if API key is provided)
    if ai_available:
        st.header("🤖 AI Features")
        show_summary = st.checkbox("AI Summary", value=True)
        show_key_points = st.checkbox("Key Points", value=True)
        show_sentiment = st.checkbox("Sentiment Analysis", value=False)
        show_questions = st.checkbox("Generate Questions", value=False)
        
        # AI settings
        st.header("🧠 AI Settings")
        enable_thinking = st.checkbox(
            "Enable AI Thinking", 
            value=False,
            help="Enables deeper reasoning but increases response time and cost"
        )
    else:
        st.header("🤖 AI Features")
        st.info("🔒 AI features require a Gemini API key")
        show_summary = False
        show_key_points = False
        show_sentiment = False
        show_questions = False
        enable_thinking = False

# Main interface
video_input = st.text_input(
    "Enter YouTube URL or Video ID:",
    placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ or dQw4w9WgXcQ",
    help="Paste a YouTube URL or enter the 11-character video ID"
)

if video_input:
    video_id = extract_video_id(video_input)
    
    if video_id:
        st.success(f"Video ID extracted: {video_id}")
        
        # Create columns for buttons
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Fetch transcript button
            if st.button("🎬 Get Transcript", type="primary"):
                with st.spinner("Fetching transcript..."):
                    transcript_data, language, is_generated = get_transcript(video_id, languages)
                    
                    if transcript_data:
                        # Store in session state
                        st.session_state.transcript_data = transcript_data
                        st.session_state.language = language
                        st.session_state.is_generated = is_generated
                        st.session_state.video_id = video_id
                        
                        st.success(f"✅ Transcript fetched! Language: {language}, Generated: {is_generated}")
        
        with col2:
            # List all available transcripts
            if st.button("📋 Show All Available"):
                with st.spinner("Checking available transcripts..."):
                    available_transcripts = get_all_available_transcripts(video_id)
                    
                    if available_transcripts:
                        st.session_state.available_transcripts = available_transcripts
                        st.session_state.show_transcript_list = True
                        st.success(f"Found {len(available_transcripts)} available transcripts!")
                    else:
                        st.error("No transcripts found for this video")
        
        with col3:
            # Clear session state
            if st.button("🗑️ Clear All"):
                # Clear transcript data but keep API key
                transcript_keys = ['transcript_data', 'available_transcripts', 'show_transcript_list', 
                                 'language', 'is_generated', 'video_id']
                for key in transcript_keys:
                    if key in st.session_state:
                        del st.session_state[key]
                st.success("🧹 Transcript data cleared!")
                st.rerun()
        
        # Show available transcripts if they exist
        if st.session_state.get('show_transcript_list', False) and st.session_state.get('available_transcripts'):
            st.subheader("📋 Available Transcripts")
            
            # Create a DataFrame for better display
            df_transcripts = pd.DataFrame(st.session_state.available_transcripts)
            st.dataframe(df_transcripts, use_container_width=True)
            
            # Allow user to select a specific transcript
            if len(st.session_state.available_transcripts) > 1:
                st.subheader("🎯 Select Specific Transcript")
                
                # Create options for selectbox
                options = []
                for transcript in st.session_state.available_transcripts:
                    label = f"{transcript['language']} ({transcript['language_code']}) - {'Generated' if transcript['is_generated'] else 'Manual'}"
                    options.append((label, transcript['language_code']))
                
                selected_option = st.selectbox(
                    "Choose a specific transcript:",
                    options,
                    format_func=lambda x: x[0]
                )
                
                if st.button("🔄 Fetch Selected Transcript"):
                    selected_lang = selected_option[1]
                    with st.spinner(f"Fetching {selected_option[0]}..."):
                        transcript_data, language, is_generated = get_transcript(video_id, [selected_lang])
                        
                        if transcript_data:
                            # Store in session state
                            st.session_state.transcript_data = transcript_data
                            st.session_state.language = language
                            st.session_state.is_generated = is_generated
                            st.session_state.video_id = video_id
                            
                            st.success(f"✅ Selected transcript fetched! Language: {language}")
    else:
        st.error("Invalid YouTube URL or Video ID")

# Add helpful information
with st.expander("ℹ️ Troubleshooting & Tips"):
    st.markdown("""
    **Common Issues & Solutions:**
    
    🔧 **No transcripts available**: Some videos don't have transcripts (captions) enabled by the creator.
    
    🔧 **API errors**: Try using the "Show All Available" button first to see what transcripts exist.
    
    🔧 **Language not found**: Use the language selector in the sidebar or check available transcripts.
    
    **Supported Video Types:**
    - ✅ Public videos with captions/subtitles
    - ✅ Auto-generated captions
    - ✅ Manual captions in multiple languages
    - ❌ Private videos
    - ❌ Age-restricted videos (without authentication)
    - ❌ Videos without any captions
    
    **Tips:**
    - Try both "Get Transcript" and "Show All Available" buttons
    - Use video ID (11 characters) if URL doesn't work
    - Check multiple language options in sidebar
    - For AI features, get a free Gemini API key from Google AI Studio
    """)

# Display results if transcript is available
if st.session_state.transcript_data is not None and len(st.session_state.transcript_data) > 0:
    transcript_data = st.session_state.transcript_data
    full_text = format_transcript_text(transcript_data)
    
    # Create tabs - conditionally show AI Analysis tab
    if ai_available:
        tab1, tab2, tab3, tab4 = st.tabs(["📄 Full Transcript", "🤖 AI Analysis", "🔍 Search", "💾 Export"])
    else:
        tab1, tab3, tab4 = st.tabs(["📄 Full Transcript", "🔍 Search", "💾 Export"])
    
    with tab1:
        st.header("Full Transcript")
        
        # Display metadata
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Language", st.session_state.language or "Unknown")
        with col2:
            st.metric("Segments", len(transcript_data))
        with col3:
            st.metric("Generated", "Yes" if st.session_state.is_generated else "No")
        with col4:
            # AI status
            ai_status = "🤖 Enabled" if ai_available else "🔒 Disabled"
            st.metric("AI Features", ai_status)
        
        # Show options for transcript display
        display_format = st.radio(
            "Display Format:",
            ["Continuous Text", "Timestamped Segments", "Table View"]
        )
        
        if display_format == "Continuous Text":
            st.text_area("Full Transcript Text", full_text, height=400)
            
        elif display_format == "Timestamped Segments":
            for entry in transcript_data:
                timestamp = format_timestamp(entry['start'])
                st.write(f"**{timestamp}** - {entry['text']}")
                
        else:  # Table View
            df = pd.DataFrame([
                {
                    'Timestamp': format_timestamp(entry['start']),
                    'Duration': f"{entry['duration']:.1f}s",
                    'Text': entry['text']
                }
                for entry in transcript_data
            ])
            st.dataframe(df, use_container_width=True)
    
    # AI Analysis tab (only show if AI is available)
    if ai_available:
        with tab2:
            st.header("🤖 AI Analysis with Gemini")
            
            if not st.session_state.gemini_api_key:
                st.warning("🔑 Please enter your Gemini API key in the sidebar to use AI features.")
            
            elif show_summary:
                st.subheader("📝 Summary")
                if st.button("Generate Summary"):
                    with st.spinner("Generating summary..."):
                        summary_prompt = "Provide a concise and comprehensive summary of the following transcript. Highlight the main topics, key insights, and important information:"
                        summary = call_gemini(summary_prompt, full_text[:4000], enable_thinking)
                        st.write(summary)
            
            if show_key_points:
                st.subheader("🎯 Key Points")
                if st.button("Extract Key Points"):
                    with st.spinner("Extracting key points..."):
                        keypoints_prompt = "Extract the most important key points and insights from this transcript. Format as bullet points:"
                        keypoints = call_gemini(keypoints_prompt, full_text[:4000], enable_thinking)
                        st.write(keypoints)
            
            if show_sentiment:
                st.subheader("😊 Sentiment Analysis")
                if st.button("Analyze Sentiment"):
                    with st.spinner("Analyzing sentiment..."):
                        sentiment_prompt = "Analyze the overall sentiment and emotional tone of this transcript. Identify any shifts in sentiment throughout:"
                        sentiment = call_gemini(sentiment_prompt, full_text[:4000], enable_thinking)
                        st.write(sentiment)
            
            if show_questions:
                st.subheader("❓ Generated Questions")
                if st.button("Generate Questions"):
                    with st.spinner("Generating questions..."):
                        questions_prompt = "Generate 5-10 thoughtful questions based on the content of this transcript that would help test comprehension:"
                        questions = call_gemini(questions_prompt, full_text[:4000], enable_thinking)
                        st.write(questions)
    
    with tab3:
        if show_search:
            st.header("🔍 Search Transcript")
            
            search_query = st.text_input("Search for specific text:", placeholder="Enter search term...")
            
            if search_query:
                results = search_transcript(transcript_data, search_query)
                
                if results:
                    st.success(f"Found {len(results)} matches:")
                    
                    for i, result in enumerate(results):
                        with st.expander(f"Match {i+1} - {result['timestamp']}"):
                            st.write(f"**Time:** {result['timestamp']}")
                            # Highlight search term
                            highlighted_text = result['text'].replace(
                                search_query, 
                                f"**{search_query}**"
                            )
                            st.write(f"**Text:** {highlighted_text}")
                else:
                    st.warning("No matches found")
    
    with tab4:
        st.header("💾 Export Options")
        
        export_format = st.selectbox(
            "Choose export format:",
            ["Text (.txt)", "JSON (.json)", "SRT Subtitles (.srt)", "CSV (.csv)"]
        )
        
        if st.button("Generate Export"):
            if export_format == "Text (.txt)":
                export_data = custom_text_formatter(transcript_data)
                file_extension = ".txt"
                mime_type = "text/plain"
                
            elif export_format == "JSON (.json)":
                export_data = custom_json_formatter(transcript_data, indent=2)
                file_extension = ".json"
                mime_type = "application/json"
                
            elif export_format == "SRT Subtitles (.srt)":
                export_data = custom_srt_formatter(transcript_data)
                file_extension = ".srt"
                mime_type = "text/plain"
                
            else:  # CSV
                export_data = custom_csv_formatter(transcript_data)
                file_extension = ".csv"
                mime_type = "text/csv"
            
            # Download button
            filename = f"transcript_{st.session_state.video_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{file_extension}"
            
            st.download_button(
                label=f"📥 Download {export_format}",
                data=export_data,
                file_name=filename,
                mime=mime_type
            )

elif st.session_state.transcript_data is not None:
    st.info("📭 No transcript data found. The video might not have captions available.")
    
else:
    # Show welcome message when no transcript is loaded
    st.markdown("""
    ## 👋 Welcome to YouTube Transcript Analyzer!
    
    **How to get started:**
    
    1. 📺 **Paste a YouTube URL** or enter a video ID in the input field above
    2. 🎬 **Click "Get Transcript"** to fetch the video's captions
    3. 📋 **Or click "Show All Available"** to see all transcript options
    4. 🤖 **[Optional] Add Gemini API key** in sidebar for AI features
    
    **What you can do:**
    
    **📄 Always Available:**
    - View and format transcripts in multiple ways
    - Search through transcripts with timestamps
    - Export in multiple formats (TXT, JSON, SRT, CSV)
    - Multi-language support
    
    **🤖 With API Key:**
    - Generate AI-powered summaries
    - Extract key points and insights  
    - Analyze sentiment and tone
    - Create comprehension questions
    
    **Supported videos:**
    - ✅ Public YouTube videos with captions
    - ✅ Videos with auto-generated subtitles
    - ✅ Multiple language options
    
    Ready to start? Enter a YouTube URL above! 🚀
    """)
    
    # Show some example URLs
    with st.expander("📋 Example Videos to Try"):
        st.markdown("""
        **Educational Content:**
        - `https://www.youtube.com/watch?v=dQw4w9WgXcQ` (Classic!)
        - `https://www.youtube.com/watch?v=aircAruvnKk` (3Blue1Brown Math)
        
        **Tech Talks:**
        - `https://www.youtube.com/watch?v=8pTEmbeENF4` (Google I/O)
        
        **Just paste any YouTube URL that has captions enabled!**
        """)
        
    # API Key information
    with st.expander("🔑 How to Get a Free Gemini API Key"):
        st.markdown("""
        **Step-by-step guide:**
        
        1. 🌐 Visit [Google AI Studio](https://ai.google.dev/)
        2. 🔑 Sign in with your Google account
        3. ➕ Click "Create API Key"
        4. 📋 Copy the generated key
        5. 📝 Paste it in the sidebar above
        
        **Benefits:**
        - ✅ Completely FREE to use
        - ✅ Generous usage limits
        - ✅ No credit card required
        - ✅ Instant activation
        
        **Privacy:**
        - 🔒 Your API key is only stored in your browser session
        - 🔒 Not saved on our servers
        - 🔒 You have full control over your usage
        """)

# Footer
st.markdown("---")

# Session Status
col1, col2, col3 = st.columns(3)
with col1:
    api_status = "🤖 AI Enabled" if st.session_state.gemini_api_key else "📄 Basic Mode"
    st.markdown(f"**Status:** {api_status}")
with col2:
    if st.session_state.transcript_data:
        transcript_status = f"📹 Transcript Loaded ({len(st.session_state.transcript_data)} segments)"
    else:
        transcript_status = "📹 No Transcript"
    st.markdown(f"**Data:** {transcript_status}")
with col3:
    language_status = st.session_state.language or "None"
    st.markdown(f"**Language:** {language_status}")

st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit, YouTube Transcript API & Google Gemini 2.5 Flash</p>
        <p><small>🔓 Open source • 🌐 No data collection • 🔑 Your API key, your control</small></p>
    </div>
    """, 
    unsafe_allow_html=True
)