
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import tempfile
from ultralytics import YOLO
import torch

st.set_page_config(
    page_title="手势识别测试系统",
    page_icon="✋",
    layout="wide"
)

# 标题
st.title("✋ 手势识别模型测试系统")
st.markdown("---")

# 侧边栏 - 模型设置
with st.sidebar:
    st.header("⚙️ 模型设置")
    
    # 查找模型
    model_files = []
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    train_folder = os.path.join(desktop, "train")
    
    if os.path.exists(train_folder):
        for root, dirs, files in os.walk(train_folder):
            for file in files:
                if file.lower().endswith('.pt'):
                    model_files.append(os.path.join(root, file))
    
    if model_files:
        model_names = [os.path.basename(p) for p in model_files]
        selected_model = st.selectbox("选择模型文件", model_names)
        
        if st.button("📥 加载模型", type="primary"):
            # 加载模型
            for path in model_files:
                if os.path.basename(path) == selected_model:
                    with st.spinner("正在加载模型..."):
                        try:
                            model = YOLO(path)
                            st.session_state.model = model
                            st.success(f"✅ 模型加载成功！")
                            
                            # 显示模型信息
                            if hasattr(model, 'names'):
                                st.info(f"类别: {list(model.names.values())}")
                        except Exception as e:
                            st.error(f"❌ 加载失败: {e}")
                    break
    else:
        st.warning("⚠️ 在train文件夹中没有找到模型文件")
    
    st.markdown("---")
    st.header("📸 测试选项")
    test_mode = st.radio("选择测试方式", ["上传图片", "摄像头拍摄"])
    
    st.markdown("---")
    st.header("⚡ 系统状态")
    if torch.cuda.is_available():
        st.success(f"GPU可用: {torch.cuda.get_device_name(0)}")
    else:
        st.info("使用CPU")

# 主界面
if 'model' not in st.session_state:
    st.warning("👈 请先在侧边栏加载模型")
else:
    model = st.session_state.model
    
    if test_mode == "上传图片":
        st.header("📤 上传图片测试")
        uploaded_file = st.file_uploader("选择图片文件", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # 显示原始图片
            image = Image.open(uploaded_file)
            st.image(image, caption="原始图片", use_column_width=True)
            
            if st.button("🔍 开始检测", type="primary"):
                with st.spinner("正在检测..."):
                    # 保存临时文件
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                        image.save(tmp.name)
                        
                        # 进行预测
                        results = model.predict(
                            source=tmp.name,
                            conf=0.25,
                            imgsz=640,
                            verbose=False
                        )
                        
                        # 显示结果
                        for result in results:
                            result_img = result.plot()  # 获取绘制了结果的图片
                            st.image(result_img, caption="检测结果", use_column_width=True)
                            
                            # 显示检测信息
                            if result.boxes is not None:
                                st.success(f"✅ 检测到 {len(result.boxes)} 个手势")
                                for i, box in enumerate(result.boxes):
                                    cls = int(box.cls[0])
                                    conf = float(box.conf[0])
                                    class_name = model.names[cls] if hasattr(model, 'names') else f"类别{cls}"
                                    st.write(f"{i+1}. {class_name} - 置信度: {conf:.2%}")
                            else:
                                st.warning("未检测到手势")
    
    else:  # 摄像头拍摄
        st.header("📷 摄像头拍摄测试")
        camera_img = st.camera_input("拍照")
        
        if camera_img:
            image = Image.open(camera_img)
            st.image(image, caption="拍摄的图片", use_column_width=True)
            
            if st.button("🔍 检测手势", type="primary"):
                with st.spinner("正在检测..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                        image.save(tmp.name)
                        results = model.predict(
                            source=tmp.name,
                            conf=0.25,
                            imgsz=640,
                            verbose=False
                        )
                        
                        for result in results:
                            result_img = result.plot()
                            st.image(result_img, caption="检测结果", use_column_width=True)
                            
                            if result.boxes is not None:
                                st.success(f"✅ 检测到 {len(result.boxes)} 个手势")
                                for i, box in enumerate(result.boxes):
                                    cls = int(box.cls[0])
                                    conf = float(box.conf[0])
                                    class_name = model.names[cls] if hasattr(model, 'names') else f"类别{cls}"
                                    st.write(f"{i+1}. {class_name} - 置信度: {conf:.2%}")

# 页脚
st.markdown("---")
st.markdown("### 📖 使用说明")
st.markdown("""
1. 在侧边栏选择并加载模型
2. 选择测试方式（上传图片或摄像头拍摄）
3. 上传图片或拍摄照片
4. 点击"开始检测"按钮
5. 查看检测结果
""")
    