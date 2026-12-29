from flask import Flask, request, jsonify
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from flask_cors import CORS 

# 初始化 Flask 應用
app = Flask(__name__)
CORS(app)
# 加載數據集
data = pd.read_csv('milknew.csv')

# 數據處理邏輯

# 預處理數據
def preprocess_data(df):
    # 刪除不需要的數據
    conditions_to_delete = (df['Temprature'] == 90) & (df['Grade'] == 'low')
    df = df[~conditions_to_delete]

    # 特徵（自變量）和目標變量
    X = df.drop(['Grade', 'pH'], axis=1)  # 不要包括 'Grade' 和 'pH' 作為自變量
    y = df['Grade']  # 'Grade' 是目標變量

    # 編碼目標變量
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # 確保列順序一致
    feature_columns = ['Temprature', 'Fat', 'Odor', 'Taste', 'Turbidity', 'Colour']
    X = X[feature_columns]  # 按照這個順序排列

    return X, y_encoded, label_encoder, feature_columns 

# 預處理數據
X, y_encoded, label_encoder, _ = preprocess_data(data)

# 數據標準化（這裡會對特徵進行標準化，改進模型效果）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 切分訓練集和測試集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42)

# 建立並訓練模型
model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
model.fit(X_train, y_train)

# 計算模型準確率
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"模型預測的準確率: {accuracy}")

# Flask 接口
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 定義特徵列的順序
        feature_columns = ['Temprature', 'Fat', 'Odor', 'Taste', 'Turbidity', 'Colour']
        
        # 接收來自前端的數據
        input_data = request.json

        # 檢查輸入的特徵是否齊全
        required_features = ['Temperature', 'Fat', 'Odor', 'Taste', 'Turbidity', 'Colour']
        if not all(feature in input_data for feature in required_features):
            return jsonify({'error': '缺少必要的特徵'}), 400

        # 構建數據幀，用於模型預測
        input_df = pd.DataFrame([{
            'Temprature': input_data['Temperature'],
            'Fat': input_data['Fat'],
            'Odor': input_data['Odor'],
            'Taste': input_data['Taste'],
            'Turbidity': input_data['Turbidity'],
            'Colour': input_data['Colour']
        }])

        # 確保預測數據的順序與訓練數據一致
        input_df = input_df[feature_columns]  # 確保順序一致

        # 對輸入數據進行標準化
        input_scaled = scaler.transform(input_df)

        # 使用模型進行預測
        prediction_encoded = model.predict(input_scaled)[0]
        prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]

        # 返回預測結果
        return jsonify({'prediction': prediction_label})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
