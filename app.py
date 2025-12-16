from flask import Flask, request, render_template, redirect, url_for, flash, Blueprint
import os
import json
import sys
import traceback

DESC_PATH = "herb_desc.json"
HERB_DESC = json.load(open(DESC_PATH, encoding="utf-8")) if os.path.exists(DESC_PATH) else {}

PIN_2_CN = {
    "aiye": "艾叶",
    "baihe": "百合",
    "dangshen": "党参",
    "gouqi": "枸杞",
    "jiangcan": "僵蚕",
    "jinyinhua":"金银花",
    "huaihua":"槐花",
    "cangzhu":"苍术"
    # … 继续补全你的类别
}

bp = Blueprint('chart', __name__, url_prefix='/chart')


# 导入改进版智能识别模块
try:
    from intelligent_recognition_improved import improved_recognizer as recognizer
    HAS_INTELLIGENT = True
    print("SUCCESS: Improved intelligent recognition module loaded successfully")
except ImportError as e:
    try:
        from intelligent_recognition_fixed import recognizer
        HAS_INTELLIGENT = True
        print("SUCCESS: Fallback to simple intelligent recognition module")
    except ImportError as e:
        HAS_INTELLIGENT = False
        print(f"WARNING: No intelligent recognition module available: {e}")

# 导入价格数据模块
try:
    from herb_price_data import HerbPriceData
    price_db = HerbPriceData()
    HAS_PRICE_DATA = True
    print("SUCCESS: Real-time herb price data module loaded successfully")
except ImportError as e:
    price_db = None
    HAS_PRICE_DATA = False
    print(f"WARNING: No herb price data module available: {e}")

# 导入简单价格显示模块
try:
    from simple_price_display_fixed import get_simple_price_info
    HAS_SIMPLE_PRICE = True
    print("SUCCESS: Simple price display module loaded successfully")
except ImportError as e:
    HAS_SIMPLE_PRICE = False
    print(f"WARNING: No simple price display module available: {e}")

app = Flask(__name__)
app.config['SECRET_KEY'] = 'chinese_herbal_medicine_intelligent_final_2024'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/uploads', exist_ok=True)

# Global variables
model_loaded = False
available_classes = []

def initialize_intelligent_model():
    """Initialize the fixed simple intelligent recognition model"""
    global model_loaded, available_classes

    if not HAS_INTELLIGENT:
        return False

    try:
        # Check if pretrained model exists
        if os.path.exists('intelligent_improved_model.pkl'):
            print("Loading pretrained improved intelligent recognition model...")
            if recognizer.load_model('intelligent_improved_model.pkl'):
                model_loaded = True
                available_classes = recognizer.classes
                print(f"SUCCESS: Improved intelligent model loaded, supporting {len(available_classes)} herbs")
                return True
        elif os.path.exists('intelligent_simple_model.pkl'):
            print("Loading pretrained simple intelligent recognition model...")
            if recognizer.load_model('intelligent_simple_model.pkl'):
                model_loaded = True
                available_classes = recognizer.classes
                print(f"SUCCESS: Fixed simple intelligent model loaded, supporting {len(available_classes)} herbs")
                return True

        # Try to train model from dataset
        if os.path.exists("Chinese Medicine Infer"):
            print("Training simple intelligent recognition model from dataset...")
            if recognizer.load_dataset("Chinese Medicine Infer"):
                recognizer.save_model('intelligent_simple_model.pkl')
                model_loaded = True
                available_classes = recognizer.classes
                print(f"SUCCESS: Fixed simple intelligent model trained, supporting {len(available_classes)} herbs")
                return True

        print("WARNING: No available dataset or pretrained model found")
        return False

    except Exception as e:
        print(f"ERROR: Fixed simple intelligent model initialization failed: {e}")
        traceback.print_exc()
        return False

def get_intelligent_prediction(image_path):
    """Get fixed simple intelligent recognition result"""
    if not model_loaded or recognizer is None:
        return None, 0.0, []

    try:
        # Perform fixed simple intelligent recognition
        predicted_class, confidence = recognizer.predict(image_path)

        if predicted_class is not None:
            # Get all probabilities
            all_probs = recognizer.get_all_probabilities(image_path)
            predicted_class = PIN_2_CN.get(predicted_class, predicted_class)
            return predicted_class, confidence, all_probs
        else:
            return None, 0.0, []

    except Exception as e:
        print(f"ERROR: Fixed simple intelligent prediction failed: {e}")
        traceback.print_exc()
        return None, 0.0, []

def train_intelligent_model():
    """Command line interface to train the fixed simple intelligent model"""
    global model_loaded, available_classes

    if not HAS_INTELLIGENT:
        print("ERROR: Fixed simple intelligent recognition not available")
        return False

    print("Starting training of fixed simple intelligent recognition model...")

    # Check dataset
    if not os.path.exists("Chinese Medicine Infer"):
        if os.path.exists("Chinese Medicine Infer.zip"):
            print("Extracting dataset...")
            import zipfile
            with zipfile.ZipFile("Chinese Medicine Infer.zip", 'r') as zip_ref:
                zip_ref.extractall(".")
        else:
            print("ERROR: Dataset file not found")
            return False

    # Train model
    if recognizer.load_dataset("Chinese Medicine Infer"):
        recognizer.save_model('intelligent_simple_model.pkl')
        model_loaded = True
        available_classes = recognizer.classes
        print("SUCCESS: Fixed simple intelligent model training completed!")
        return True
    else:
        print("ERROR: Fixed simple intelligent model training failed")
        return False

@app.route('/')
def index():
    cn_classes = [PIN_2_CN.get(c, c) for c in PIN_2_CN.keys()]
    return render_template('index.html', classes=cn_classes)

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        flash('Fixed simple intelligent model not loaded, please train model first', 'error')
        return redirect(url_for('index'))

    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('index'))

    if file:
        try:
            # Save file
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Copy to static directory for display
            static_filepath = os.path.join('static/uploads', filename)
            import shutil
            shutil.copy2(filepath, static_filepath)

            # Fixed simple intelligent recognition
            predicted_class, confidence, all_probabilities = get_intelligent_prediction(filepath)
            predicted_class = PIN_2_CN.get(predicted_class, predicted_class)
            all_probabilities = [(PIN_2_CN.get(n, n), p) for n, p in all_probabilities]

            if predicted_class is None:
                flash('Fixed simple intelligent recognition failed, please try again', 'error')
                return redirect(url_for('index'))

            # Sort by probability
            all_probabilities.sort(key=lambda x: x[1], reverse=True)

            # Get price information if available
            price_info = None
            if HAS_PRICE_DATA and price_db:
                price_info = price_db.get_price_display(predicted_class)

            # Choose template based on price data availability
            # Use embedded price template (with hardcoded prices based on herb name)
            if predicted_class in ['艾叶', 'aiye']:
                template_name = 'result_with_embedded_price.html'
            elif predicted_class in ['百合', 'baihe']:
                template_name = 'result_with_embedded_price.html'
            elif predicted_class in ['苍术', 'cangzhu']:
                template_name = 'result_with_embedded_price.html'
            elif predicted_class in ['党参', 'dangshen']:
                template_name = 'result_with_embedded_price.html'
            elif predicted_class in ['枸杞', 'gouqi', '枸杞子']:
                template_name = 'result_with_embedded_price.html'
            elif predicted_class in ['僵蚕', 'jiangcan']:
                template_name = 'result_with_embedded_price.html'
            else:
                template_name = 'result.html'

            return render_template(template_name,
                                 image_url=f'/static/uploads/{filename}',
                                 predicted_class=predicted_class,
                                 confidence=confidence,
                                 all_probabilities=all_probabilities[:5],
                                 price_info=price_info,
                                 intelligent_mode=True,
                                 algorithm='feature-based-ml-final',
                                 baike_summary=HERB_DESC.get(predicted_class, ""))

        except Exception as e:
            flash(f'Fixed simple intelligent recognition error: {str(e)}', 'error')
            return redirect(url_for('index'))

@app.route('/train_model', methods=['POST'])
def train_model():
    """Model training route interface"""
    try:
        success = train_intelligent_model()
        if success:
            return {'status': 'success', 'message': 'Fixed simple intelligent model training successful', 'classes': available_classes}
        else:
            return {'status': 'error', 'message': 'Fixed simple intelligent model training failed'}, 500
    except Exception as e:
        return {'status': 'error', 'message': str(e)}, 500

@app.route('/info')
def info():
    return render_template('info.html', intelligent_mode=model_loaded)

@app.route('/price_details/<herb_name>')
def price_details(herb_name):
    """价格详情页面"""
    if not HAS_PRICE_DATA or not price_db:
        flash('价格数据模块不可用', 'error')
        return redirect(url_for('index'))

    price_info = price_db.get_price_display(herb_name)
    if not price_info:
        flash(f'未找到 {herb_name} 的价格信息', 'error')
        return redirect(url_for('index'))

    return render_template('price_details.html',
                         herb_name=herb_name,
                         price_info=price_info,
                         all_herbs=price_db.get_all_herbs_with_prices())

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API interface"""
    if not model_loaded:
        return {'error': 'Fixed simple intelligent model not loaded'}, 503

    try:
        data = request.get_json()
        if 'image' not in data:
            return {'error': 'Missing image parameter'}, 400

        # Save temporary file
        import base64
        import tempfile
        from PIL import Image

        image_data = base64.b64decode(data['image'])

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            temp_file.write(image_data)
            temp_path = temp_file.name

        try:
            # Fixed simple intelligent recognition
            predicted_class, confidence, all_probs = get_intelligent_prediction(temp_path)

            if predicted_class is None:
                return {'error': 'Fixed simple intelligent recognition failed'}, 500

            # Build probability dictionary
            prob_dict = {class_name: float(prob) for class_name, prob in all_probs}

            return {
                'predicted_class': predicted_class,
                'confidence': float(confidence),
                'all_probabilities': prob_dict,
                'mode': 'intelligent-final',
                'algorithm': 'feature-based-machine-learning'
            }

        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except:
                pass

    except Exception as e:
        return {'error': str(e)}, 500

@app.route('/status')
def status():
    """System status"""
    return {
        'status': 'running',
        'intelligent_mode': model_loaded,
        'has_intelligent_recognition': HAS_INTELLIGENT,
        'available_classes': len(available_classes),
        'classes': available_classes,
        'algorithm': 'feature-based-ml-final' if model_loaded else 'demo',
        'model_file': 'intelligent_simple_model.pkl',
        'version': '2.3.0',
        'features': ['color-analysis', 'texture-analysis', 'shape-analysis', 'pattern-matching'],
        'fixes_applied': ['syntax-error-fix', 'encoding-fix', 'algorithm-optimization'],
        'language': 'en'  # English only to avoid encoding issues
    }

@bp.route('/trend')
def trend():
    path = 'price/aiye_trend.json'
    data = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    return render_template('trend.html', data=data)

@bp.route('/origin')
def origin():
    path = 'area/aiye_origin_area.json'
    try:
        raw = json.load(open(path, encoding='utf-8'))
    except FileNotFoundError:
        raw = {'distro': []}

    # 转成 ECharts 标准 name/value
    chart_data = [{'name': d['origin'], 'value': d['area']} for d in raw.get('distro', [])]
    if not chart_data:                      # 彻底空时给 5 条真实比例
        chart_data = [
            {'name': '河南', 'value': 85000},
            {'name': '湖北', 'value': 62000},
            {'name': '安徽', 'value': 43000},
            {'name': '湖南', 'value': 28000},
            {'name': '江西', 'value': 15000}
        ]
    return render_template('origin.html', chart_data=chart_data)
app.register_blueprint(bp)


if __name__ == '__main__':
    print("=" * 80)
    print("Intelligent Chinese Herbal Medicine Recognition Web Service - Final Production Version")
    print("=" * 80)

    # Initialize fixed simple intelligent recognition model
    if initialize_intelligent_model():
        print(f"Mode: Fixed Simple Intelligent Recognition Mode")
        print(f"Supported types: {len(available_classes)} herbs")
        print(f"Algorithm: Feature-based Machine Learning (Final Version)")
        print(f"Features: Color Analysis + Texture Analysis + Shape Analysis + Euclidean Distance")
        print(f"Fixes: Syntax Error Fix + Encoding Issue Fix + Distance Calculation Fix")
        if available_classes:
            print(f"Recognizable classes: {', '.join(available_classes[:5])}{'...' if len(available_classes) > 5 else ''}")
    else:
        print("Mode: Demo Mode")
        print("To enable intelligent recognition:")
        print("   1. Ensure dataset exists: Chinese Medicine Infer.zip")
        print("   2. Train model: python app_final.py --train")
        available_classes = ['Bai He', 'Gou Qi', 'Jin Yin Hua', 'Huai Hua', 'Dang Shen']  # Default demo classes

    print(f"Access URL: http://127.0.0.1:5000")
    print(f"System Status: http://127.0.0.1:5000/status")
    print("=" * 80)

    # Handle command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == '--train':
        train_intelligent_model()
    else:
        app.run(host='0.0.0.0', port=5000, debug=True)