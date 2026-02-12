from flask import Flask, render_template, request, send_file, flash, redirect, url_for, Response, jsonify
import os
from PIL import Image, ImageChops, ImageDraw, ImageFont
from werkzeug.utils import secure_filename
import time
import threading
import numpy as np
import cv2
import json
import zipfile
import io
try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['COMPRESSED_FOLDER'] = 'compressed'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'gif', 'png', 'jpg', 'jpeg', 'bmp', 'webp', 'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# 预设尺寸配置
PRESETS = {
    '一寸照': {'width': 295, 'height': 413},
    '二寸照': {'width': 413, 'height': 626},
    '小一寸': {'width': 260, 'height': 378},
    '大一寸': {'width': 390, 'height': 567},
    '身份证': {'width': 358, 'height': 441},
    '护照': {'width': 390, 'height': 567},
    '微信头像': {'width': 500, 'height': 500},
    '微信表情': {'width': 240, 'height': 240},
    '朋友圈': {'width': 1280, 'height': 1280},
    '小红书': {'width': 1242, 'height': 1660},
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def safe_remove(filepath, max_retries=3):
    """安全删除文件，带重试机制"""
    for i in range(max_retries):
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
            return True
        except PermissionError:
            if i < max_retries - 1:
                time.sleep(0.5)  # 等待0.5秒后重试
            else:
                return False
        except Exception:
            return False
    return False

def resize_image(img, mode, quality, scale, width, height, keep_ratio=True):
    """
    调整图片尺寸
    :param img: PIL Image对象
    :param mode: 压缩模式 ('quality' | 'scale' | 'resolution')
    :param quality: 质量参数
    :param scale: 缩放比例 (用于scale模式)
    :param width: 目标宽度 (用于resolution模式)
    :param height: 目标高度 (用于resolution模式)
    :param keep_ratio: 是否保持宽高比
    :return: 调整后的Image对象和目标尺寸
    """
    if mode == 'quality':
        # 质量模式：保持原尺寸
        return img, (img.width, img.height)
    elif mode == 'scale':
        # 比例模式：按百分比缩放
        new_width = int(img.width * scale)
        new_height = int(img.height * scale)
        resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        return resized, (new_width, new_height)
    elif mode == 'resolution':
        # 分辨率模式：固定像素
        if keep_ratio:
            # 保持比例，使用thumbnail
            img_copy = img.copy()
            img_copy.thumbnail((width, height), Image.Resampling.LANCZOS)
            return img_copy, (img_copy.width, img_copy.height)
        else:
            # 不保持比例，直接resize
            resized = img.resize((width, height), Image.Resampling.LANCZOS)
            return resized, (width, height)
    return img, (img.width, img.height)

def compress_image(input_path, output_path, mode='quality', quality=85, scale=1.0, width=None, height=None, keep_ratio=True):
    """
    通用图片压缩函数
    :param input_path: 输入文件路径
    :param output_path: 输出文件路径
    :param mode: 压缩模式 ('quality' | 'scale' | 'resolution')
    :param quality: 质量 (1-100)
    :param scale: 缩放比例 (0.1-1.0，用于scale模式)
    :param width: 目标宽度 (用于resolution模式)
    :param height: 目标高度 (用于resolution模式)
    :param keep_ratio: 是否保持宽高比
    :return: 压缩后的文件大小
    """
    # 获取文件格式
    file_ext = os.path.splitext(input_path)[1].lower()

    with Image.open(input_path) as img:
        # 保存原始信息
        original_format = img.format
        original_mode = img.mode

        # 处理GIF动画
        if file_ext in ['.gif'] and getattr(img, 'is_animated', False):
            return compress_animated_gif(input_path, output_path, mode, quality, scale, width, height, keep_ratio)

        # 转换RGBA到RGB (JPEG不支持透明度)
        if original_mode in ('RGBA', 'LA', 'P') and file_ext in ['.jpg', '.jpeg']:
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            if original_mode == 'P':
                img = img.convert('RGBA')
            rgb_img.paste(img, mask=img.split()[-1] if original_mode in ('RGBA', 'LA') else None)
            img = rgb_img

        # 调整尺寸
        processed_img, target_size = resize_image(img, mode, quality, scale, width or img.width, height or img.height, keep_ratio)

        # 根据格式选择压缩策略
        save_kwargs = {'optimize': True}

        if file_ext in ['.jpg', '.jpeg']:
            save_kwargs['quality'] = quality
            save_kwargs['progressive'] = True
            processed_img.save(output_path, 'JPEG', **save_kwargs)
        elif file_ext == '.png':
            # PNG质量转换为压缩级别 (0-9)
            compress_level = int((100 - quality) / 100 * 9)
            save_kwargs['compress_level'] = max(0, min(9, compress_level))
            processed_img.save(output_path, 'PNG', **save_kwargs)
        elif file_ext == '.webp':
            save_kwargs['quality'] = quality
            processed_img.save(output_path, 'WEBP', **save_kwargs)
        elif file_ext == '.bmp':
            # BMP没有压缩选项，转换为JPEG
            output_path = output_path.replace('.bmp', '.jpg')
            save_kwargs['quality'] = quality
            save_kwargs['progressive'] = True
            processed_img.save(output_path, 'JPEG', **save_kwargs)
        else:
            # 其他格式使用原格式保存
            processed_img.save(output_path, original_format, **save_kwargs)

    compressed_size = os.path.getsize(output_path)
    return compressed_size

def calculate_frame_similarity(frame1, frame2):
    """
    计算两帧之间的相似度（0-1之间，1表示完全相同）
    """
    try:
        # 确保两帧大小相同
        if frame1.size != frame2.size:
            return 0.0

        # 转换为RGB模式进行比较
        if frame1.mode != 'RGB':
            frame1 = frame1.convert('RGB')
        if frame2.mode != 'RGB':
            frame2 = frame2.convert('RGB')

        # 使用numpy计算差异
        arr1 = np.array(frame1)
        arr2 = np.array(frame2)

        # 计算均方误差
        mse = np.mean((arr1.astype(float) - arr2.astype(float)) ** 2)

        # 转换为相似度（0-1）
        # MSE越小，相似度越高
        max_mse = 255 ** 2  # 最大可能的MSE
        similarity = 1 - (mse / max_mse)

        return similarity
    except Exception as e:
        print(f"计算相似度时出错: {e}")
        return 0.0

def remove_duplicate_frames(frames, durations, similarity_threshold=0.95):
    """
    删除相似的重复帧（智能策略）
    :param frames: 帧列表
    :param durations: 每帧持续时间列表
    :param similarity_threshold: 相似度阈值（0-1），超过此值认为是重复帧
    :return: 去重后的帧列表和持续时间列表

    策略：
    - 如果连续相同帧 <= 3帧：保留所有帧（保持原有节奏）
    - 如果连续相同帧 > 3帧：只保留前3帧，完全删除后续相同帧（加快速度）
    - 最后8帧始终保留，不进行抽帧处理（保证循环流畅）
    """
    if len(frames) <= 9:  # 如果总帧数 <= 9，不进行抽帧
        return frames, durations

    # 分离最后8帧
    last_8_frames = frames[-8:]
    last_8_durations = durations[-8:]

    # 只对前面的帧进行抽帧处理
    frames_to_process = frames[:-8]
    durations_to_process = durations[:-8]

    # 如果处理的帧数为0，直接返回
    if len(frames_to_process) == 0:
        return frames, durations

    filtered_frames = [frames_to_process[0]]
    filtered_durations = [durations_to_process[0]]

    consecutive_similar_count = 1  # 连续相似帧计数（包括基准帧，所以从1开始）
    similar_frames_buffer = []  # 缓存连续相似的帧（不包括基准帧）
    similar_durations_buffer = []  # 缓存连续相似帧的持续时间

    for i in range(1, len(frames_to_process)):
        # 计算当前帧与基准帧的相似度
        # 修复索引错误：确保索引不会越界
        if len(similar_frames_buffer) > 0:
            base_frame_index = len(filtered_frames) - 1 - len(similar_frames_buffer)
            if base_frame_index < 0 or base_frame_index >= len(filtered_frames):
                base_frame = filtered_frames[-1]
            else:
                base_frame = filtered_frames[base_frame_index]
        else:
            base_frame = filtered_frames[-1]

        similarity = calculate_frame_similarity(base_frame, frames_to_process[i])

        if similarity >= similarity_threshold:
            # 相似帧
            consecutive_similar_count += 1
            similar_frames_buffer.append(frames_to_process[i])
            similar_durations_buffer.append(durations_to_process[i])
        else:
            # 不相似帧，处理之前缓存的相似帧
            if consecutive_similar_count > 0:
                if consecutive_similar_count <= 3:
                    # 连续相似帧总数 <= 3，保留所有缓存的帧
                    filtered_frames.extend(similar_frames_buffer)
                    filtered_durations.extend(similar_durations_buffer)
                else:
                    # 连续相似帧总数 > 3，只保留前2个缓存帧（加上基准帧共3帧）
                    # 完全删除第3个及以后的相同帧，不累加时间
                    keep_count = min(2, len(similar_frames_buffer))
                    filtered_frames.extend(similar_frames_buffer[:keep_count])
                    filtered_durations.extend(similar_durations_buffer[:keep_count])

            # 重置缓存和计数器
            consecutive_similar_count = 1  # 当前不相似的帧成为新的基准帧
            similar_frames_buffer = []
            similar_durations_buffer = []

            # 添加当前不相似的帧
            filtered_frames.append(frames_to_process[i])
            filtered_durations.append(durations_to_process[i])

    # 处理最后剩余的相似帧缓存
    if consecutive_similar_count > 0 and similar_frames_buffer:
        if consecutive_similar_count <= 3:
            filtered_frames.extend(similar_frames_buffer)
            filtered_durations.extend(similar_durations_buffer)
        else:
            keep_count = min(2, len(similar_frames_buffer))
            filtered_frames.extend(similar_frames_buffer[:keep_count])
            filtered_durations.extend(similar_durations_buffer[:keep_count])

    # 添加最后8帧（始终保留）
    filtered_frames.extend(last_8_frames)
    filtered_durations.extend(last_8_durations)

    removed_count = len(frames) - len(filtered_frames)
    if removed_count > 0:
        print(f"抽帧完成：原始 {len(frames)} 帧 -> 压缩后 {len(filtered_frames)} 帧（删除 {removed_count} 帧，保留最后8帧）")

    return filtered_frames, filtered_durations

def compress_animated_gif(input_path, output_path, mode, quality, scale, width, height, keep_ratio, enable_frame_reduction=True):
    """
    压缩GIF动画
    :param enable_frame_reduction: 是否启用抽帧功能
    """
    with Image.open(input_path) as img:
        frames = []
        durations = []

        try:
            while True:
                frame = img.copy()

                # 调整尺寸
                processed_frame, _ = resize_image(frame, mode, quality, scale, width or img.width, height or img.height, keep_ratio)

                # 转换为P模式（调色板模式）以减小文件大小
                if processed_frame.mode != 'P':
                    # 使用自适应调色板，最多256色
                    processed_frame = processed_frame.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=256)

                frames.append(processed_frame)

                # 保存帧持续时间
                durations.append(img.info.get('duration', 100))

                img.seek(img.tell() + 1)
        except EOFError:
            pass

        # 抽帧处理
        if enable_frame_reduction and len(frames) > 10:
            # 根据质量参数调整相似度阈值
            # 质量越低，阈值越低，删除更多帧
            similarity_threshold = 0.85 + (quality / 100) * 0.1  # 0.85-0.95
            frames, durations = remove_duplicate_frames(frames, durations, similarity_threshold)

        # 保存动画GIF
        if frames:
            # 进一步优化：减少颜色数量
            colors = max(32, min(256, int(256 * quality / 100)))

            # 重新量化所有帧到统一的调色板
            optimized_frames = []
            for frame in frames:
                if frame.mode != 'P':
                    frame = frame.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=colors)
                optimized_frames.append(frame)

            optimized_frames[0].save(
                output_path,
                save_all=True,
                append_images=optimized_frames[1:],
                optimize=True,
                duration=durations,
                loop=img.info.get('loop', 0)
            )

    return os.path.getsize(output_path)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get_presets', methods=['GET'])
def get_presets():
    """返回预设尺寸配置"""
    return jsonify(PRESETS)

@app.route('/estimate', methods=['POST'])
def estimate_compression():
    """
    压缩预估API
    返回预估的压缩后大小
    """
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有文件名'}), 400

    try:
        # 读取图片信息
        img = Image.open(file.stream)
        original_width = img.width
        original_height = img.height
        original_format = img.format
        file.stream.seek(0)  # 重置流位置

        # 获取原始文件大小
        file.stream.seek(0, 2)  # 移到文件末尾
        original_size = file.stream.tell()
        file.stream.seek(0)  # 重置

        # 获取压缩参数
        mode = request.form.get('mode', 'quality')
        quality = int(request.form.get('quality', 85))
        scale = float(request.form.get('scale', 100)) / 100
        width = int(request.form.get('width', original_width))
        height = int(request.form.get('height', original_height))
        keep_ratio = request.form.get('keep_ratio', 'true').lower() == 'true'

        # 计算目标尺寸
        if mode == 'quality':
            target_width = original_width
            target_height = original_height
        elif mode == 'scale':
            target_width = int(original_width * scale)
            target_height = int(original_height * scale)
        elif mode == 'resolution':
            if keep_ratio:
                # 计算保持比例后的实际尺寸
                ratio = min(width / original_width, height / original_height)
                target_width = int(original_width * ratio)
                target_height = int(original_height * ratio)
            else:
                target_width = width
                target_height = height
        else:
            target_width = original_width
            target_height = original_height

        # 预估压缩后大小（基于经验公式）
        file_ext = os.path.splitext(file.filename)[1].lower()

        if file_ext in ['.jpg', '.jpeg', '.bmp']:
            # JPEG: size ≈ width * height * quality / 10000
            estimated_size = target_width * target_height * quality / 10000
        elif file_ext == '.png':
            # PNG: size ≈ width * height * 0.5 * (quality/100)
            estimated_size = target_width * target_height * 0.5 * (quality / 100)
        elif file_ext == '.gif':
            # GIF: 考虑动画帧数
            frame_count = getattr(img, 'n_frames', 1)
            estimated_size = target_width * target_height * 0.3 * frame_count * (quality / 100)
        elif file_ext == '.webp':
            # WebP: 类似JPEG
            estimated_size = target_width * target_height * quality / 12000
        else:
            # 其他格式，使用保守估计
            estimated_size = target_width * target_height * 0.5

        # 确保预估值合理
        estimated_size = max(1024, min(estimated_size, original_size))

        # 计算压缩率
        estimated_ratio = ((original_size - estimated_size) / original_size) * 100 if original_size > 0 else 0

        return jsonify({
            'original_size': original_size,
            'original_resolution': f"{original_width}x{original_height}",
            'target_resolution': f"{target_width}x{target_height}",
            'estimated_size': int(estimated_size),
            'estimated_ratio': round(estimated_ratio, 1),
            'format': original_format
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/preview', methods=['POST'])
def preview_image():
    """生成实时预览图"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']

    if file.filename == '':
        return Response('没有选择文件', status=400)

    if file and allowed_file(file.filename):
        # 保存临时文件
        original_name = file.filename
        name_without_ext = os.path.splitext(original_name)[0]
        ext = os.path.splitext(original_name)[1]
        safe_name = secure_filename(name_without_ext)
        filename = f"{safe_name}{ext}"

        timestamp = str(int(time.time()))
        original_filename = f"preview_{timestamp}_{filename}"
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
        file.save(upload_path)

        # 获取压缩参数
        mode = request.form.get('mode', 'quality')
        quality = int(request.form.get('quality', 85))
        scale = float(request.form.get('scale', 100)) / 100
        width = request.form.get('width')
        height = request.form.get('height')
        keep_ratio = request.form.get('keep_ratio', 'true').lower() == 'true'

        # 转换width/height为整数
        if width:
            width = int(width)
        if height:
            height = int(height)

        # 生成预览文件
        preview_filename = f"preview_{original_filename}"
        if ext.lower() == '.bmp':
            preview_filename = preview_filename.replace('.bmp', '.jpg')

        preview_path = os.path.join(app.config['COMPRESSED_FOLDER'], preview_filename)

        try:
            # 压缩生成预览
            compress_image(
                upload_path,
                preview_path,
                mode=mode,
                quality=quality,
                scale=scale,
                width=width,
                height=height,
                keep_ratio=keep_ratio
            )

            # 清理上传文件
            safe_remove(upload_path)

            # 返回预览图片
            response = send_file(preview_path, mimetype='image/jpeg')

            # 延迟清理预览文件（10秒后）
            def delayed_cleanup():
                time.sleep(10)
                safe_remove(preview_path)

            threading.Thread(target=delayed_cleanup, daemon=True).start()

            return response

        except Exception as e:
            # 清理临时文件
            safe_remove(upload_path)
            safe_remove(preview_path)
            return Response(f'预览生成失败: {str(e)}', status=500)

    else:
        return Response('不支持的文件格式', status=400)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']

    if file.filename == '':
        return Response('没有选择文件', status=400)

    if file and allowed_file(file.filename):
        # 安全处理文件名，确保保留扩展名
        original_name = file.filename
        # 分离文件名和扩展名
        name_without_ext = os.path.splitext(original_name)[0]
        ext = os.path.splitext(original_name)[1]  # 包含点，例如 '.gif'

        # 对文件名部分进行安全处理
        safe_name = secure_filename(name_without_ext)
        # 重新组合，确保扩展名存在
        filename = f"{safe_name}{ext}"

        timestamp = str(int(time.time()))
        original_filename = f"{timestamp}_{filename}"
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
        file.save(upload_path)

        # 获取压缩参数
        mode = request.form.get('mode', 'quality')
        quality = int(request.form.get('quality', 85))
        scale = float(request.form.get('scale', 100)) / 100
        width = request.form.get('width')
        height = request.form.get('height')
        keep_ratio = request.form.get('keep_ratio', 'true').lower() == 'true'

        # 转换width/height为整数
        if width:
            width = int(width)
        if height:
            height = int(height)

        # 压缩文件
        compressed_filename = f"compressed_{original_filename}"
        # BMP可能会转换为JPG
        if ext.lower() == '.bmp':
            compressed_filename = compressed_filename.replace('.bmp', '.jpg')

        compressed_path = os.path.join(app.config['COMPRESSED_FOLDER'], compressed_filename)

        try:
            original_size = os.path.getsize(upload_path)
            compressed_size = compress_image(
                upload_path,
                compressed_path,
                mode=mode,
                quality=quality,
                scale=scale,
                width=width,
                height=height,
                keep_ratio=keep_ratio
            )

            # 计算压缩率
            compression_ratio = (1 - compressed_size / original_size) * 100

            # 清理上传文件（使用安全删除）
            safe_remove(upload_path)

            # 确定下载文件名
            download_name = f"compressed_{filename}"
            if ext.lower() == '.bmp':
                download_name = download_name.replace('.bmp', '.jpg')

            # 发送文件
            response = send_file(
                compressed_path,
                as_attachment=True,
                download_name=download_name
            )

            # 延迟清理压缩文件（5秒后）
            def delayed_cleanup():
                time.sleep(5)
                safe_remove(compressed_path)

            threading.Thread(target=delayed_cleanup, daemon=True).start()

            return response

        except Exception as e:
            # 清理临时文件（使用安全删除）
            safe_remove(upload_path)
            safe_remove(compressed_path)
            return Response(f'压缩失败: {str(e)}', status=500)

    else:
        return Response('不支持的文件格式', status=400)

def transform_image(input_path, output_path, operation):
    """
    图片变换操作（旋转、镜像）
    :param input_path: 输入文件路径
    :param output_path: 输出文件路径
    :param operation: 操作类型 ('rotate_90' | 'rotate_180' | 'rotate_270' | 'flip_horizontal' | 'flip_vertical')
    :return: 处理后的文件大小
    """
    file_ext = os.path.splitext(input_path)[1].lower()

    with Image.open(input_path) as img:
        # 处理GIF动画
        if file_ext == '.gif' and getattr(img, 'is_animated', False):
            frames = []
            durations = []

            try:
                while True:
                    frame = img.copy()

                    # 应用变换
                    if operation == 'rotate_90':
                        frame = frame.rotate(-90, expand=True)
                    elif operation == 'rotate_180':
                        frame = frame.rotate(180, expand=True)
                    elif operation == 'rotate_270':
                        frame = frame.rotate(90, expand=True)
                    elif operation == 'flip_horizontal':
                        frame = frame.transpose(Image.FLIP_LEFT_RIGHT)
                    elif operation == 'flip_vertical':
                        frame = frame.transpose(Image.FLIP_TOP_BOTTOM)

                    frames.append(frame)
                    durations.append(img.info.get('duration', 100))
                    img.seek(img.tell() + 1)
            except EOFError:
                pass

            # 保存动画GIF
            if frames:
                frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=frames[1:],
                    optimize=True,
                    duration=durations,
                    loop=img.info.get('loop', 0)
                )
        else:
            # 处理静态图片
            if operation == 'rotate_90':
                processed = img.rotate(-90, expand=True)
            elif operation == 'rotate_180':
                processed = img.rotate(180, expand=True)
            elif operation == 'rotate_270':
                processed = img.rotate(90, expand=True)
            elif operation == 'flip_horizontal':
                processed = img.transpose(Image.FLIP_LEFT_RIGHT)
            elif operation == 'flip_vertical':
                processed = img.transpose(Image.FLIP_TOP_BOTTOM)
            else:
                processed = img

            # 保存
            processed.save(output_path, quality=95, optimize=True)

    return os.path.getsize(output_path)

def add_text_to_image(input_path, output_path, text, font_size=40, color='white', position='bottom',
                      stroke_width=0, stroke_color='black', shadow=False, shadow_offset=2,
                      font_path=None, x_pos=None, y_pos=None, rotation=0, effect='none', effect_speed='normal',
                      direction='horizontal', diagonal_angle=45, char_spacing=1.0):
    """
    在图片上添加文字
    :param input_path: 输入文件路径
    :param output_path: 输出文件路径
    :param text: 要添加的文字
    :param font_size: 字体大小
    :param color: 文字颜色
    :param position: 位置 ('top' | 'center' | 'bottom' | 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right')
    :param stroke_width: 描边宽度
    :param stroke_color: 描边颜色
    :param shadow: 是否添加阴影
    :param shadow_offset: 阴影偏移量
    :param font_path: 字体文件路径
    :param x_pos: 自定义X坐标（如果提供则忽略position参数）
    :param y_pos: 自定义Y坐标（如果提供则忽略position参数）
    :param rotation: 旋转角度（度数）
    :param effect: 特效类型 ('none' | 'blink' | 'rainbow' | 'pulse' | 'neon' | 'shake' | 'wave')
    :param effect_speed: 特效速度 ('slow' | 'normal' | 'fast')
    :param direction: 文字排列方向 ('horizontal' | 'vertical' | 'diagonal')
    :param diagonal_angle: 斜排角度（度数）
    :param char_spacing: 字间距倍数（0.3-2.0）
    :return: 处理后的文件大小
    """
    file_ext = os.path.splitext(input_path)[1].lower()

    # 加载字体
    try:
        if font_path and font_path != 'default' and os.path.exists(font_path):
            font = ImageFont.truetype(font_path, font_size)
        else:
            # 尝试加载默认字体
            font_paths = [
                'C:/Windows/Fonts/msyh.ttc',  # 微软雅黑
                'C:/Windows/Fonts/simhei.ttf',  # 黑体
                'C:/Windows/Fonts/simsun.ttc',  # 宋体
                'C:/Windows/Fonts/arial.ttf',  # Arial
            ]
            font = None
            for fp in font_paths:
                if os.path.exists(fp):
                    try:
                        font = ImageFont.truetype(fp, font_size)
                        break
                    except:
                        continue

            if font is None:
                font = ImageFont.load_default()
    except:
        font = ImageFont.load_default()

    with Image.open(input_path) as img:
        # 处理GIF动画
        if file_ext == '.gif' and getattr(img, 'is_animated', False):
            frames = []
            durations = []
            frame_index = 0

            try:
                while True:
                    frame = img.copy()
                    # 转换为RGBA以支持透明度
                    if frame.mode != 'RGBA':
                        frame = frame.convert('RGBA')

                    # 添加文字（带特效）
                    frame = add_text_to_frame_with_effect(
                        frame, text, font, color, position, stroke_width, stroke_color,
                        shadow, shadow_offset, x_pos, y_pos, rotation,
                        effect, effect_speed, frame_index, font_size, direction, diagonal_angle, char_spacing
                    )

                    frames.append(frame)
                    durations.append(img.info.get('duration', 100))
                    frame_index += 1
                    img.seek(img.tell() + 1)
            except EOFError:
                pass

            # 保存动画GIF
            if frames:
                # 转换为P模式
                p_frames = []
                for frame in frames:
                    p_frame = frame.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=256)
                    p_frames.append(p_frame)

                p_frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=p_frames[1:],
                    optimize=True,
                    duration=durations,
                    loop=img.info.get('loop', 0)
                )
        else:
            # 处理静态图片
            if img.mode != 'RGBA':
                img = img.convert('RGBA')

            processed = add_text_to_frame(img, text, font, color, position, stroke_width, stroke_color,
                                        shadow, shadow_offset, x_pos, y_pos, rotation, direction, diagonal_angle, char_spacing)

            # 保存
            if file_ext in ['.jpg', '.jpeg']:
                processed = processed.convert('RGB')
            processed.save(output_path, quality=95, optimize=True)

    return os.path.getsize(output_path)

def add_text_to_frame_with_effect(frame, text, font, color, position, stroke_width, stroke_color,
                                  shadow, shadow_offset, x_pos, y_pos, rotation,
                                  effect, effect_speed, frame_index, base_font_size,
                                  direction='horizontal', diagonal_angle=45, char_spacing=1.0):
    """在单帧图片上添加带特效的文字"""
    import colorsys
    import math
    import random

    # 根据速度设置周期
    speed_multiplier = {'slow': 0.5, 'normal': 1.0, 'fast': 2.0}.get(effect_speed, 1.0)

    # 应用特效
    if effect == 'blink':
        # 闪烁效果：每隔几帧显示/隐藏
        cycle = int(10 / speed_multiplier)
        if (frame_index // cycle) % 2 == 0:
            return frame  # 不显示文字

    elif effect == 'rainbow':
        # 彩虹变色效果
        cycle = 30 / speed_multiplier
        hue = (frame_index / cycle) % 1.0
        rgb = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
        color = f'#{int(rgb[0]*255):02x}{int(rgb[1]*255):02x}{int(rgb[2]*255):02x}'

    elif effect == 'pulse':
        # 呼吸大小效果
        cycle = 20 / speed_multiplier
        scale = 0.8 + 0.4 * abs(math.sin(frame_index * math.pi / cycle))
        new_font_size = int(base_font_size * scale)
        # 重新加载字体
        try:
            font = ImageFont.truetype(font.path, new_font_size)
        except:
            pass

    elif effect == 'neon':
        # 霓虹发光效果：增加描边宽度和多层描边
        stroke_width = 4
        # 添加发光效果（通过多次绘制半透明描边）
        temp_frame = frame.copy()
        draw = ImageDraw.Draw(temp_frame, 'RGBA')

        # 计算位置
        img_width, img_height = frame.size
        if x_pos is not None and y_pos is not None:
            x = int(x_pos)
            y = int(y_pos)
        else:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            margin = 20
            if position == 'center':
                x = (img_width - text_width) // 2
                y = (img_height - text_height) // 2
            else:
                x = (img_width - text_width) // 2
                y = img_height - text_height - margin

        # 绘制发光层
        for i in range(3, 0, -1):
            alpha = int(100 / i)
            glow_color = (*ImageDraw.ImageColor.getrgb(color), alpha)
            draw.text((x, y), text, font=font, fill=glow_color, stroke_width=stroke_width + i*2, stroke_fill=glow_color)

        return add_text_to_frame(temp_frame, text, font, color, position, stroke_width, stroke_color,
                                shadow, shadow_offset, x_pos, y_pos, rotation, direction, diagonal_angle, char_spacing)

    elif effect == 'shake':
        # 抖动效果
        random.seed(frame_index)
        shake_amount = 3 * speed_multiplier
        if x_pos is not None:
            x_pos = x_pos + random.randint(-int(shake_amount), int(shake_amount))
        if y_pos is not None:
            y_pos = y_pos + random.randint(-int(shake_amount), int(shake_amount))

    elif effect == 'wave':
        # 波浪效果：上下移动
        cycle = 15 / speed_multiplier
        wave_amount = 10
        if y_pos is not None:
            y_pos = y_pos + wave_amount * math.sin(frame_index * 2 * math.pi / cycle)

    # 调用原始函数绘制文字
    return add_text_to_frame(frame, text, font, color, position, stroke_width, stroke_color,
                            shadow, shadow_offset, x_pos, y_pos, rotation, direction, diagonal_angle, char_spacing)

def add_text_to_frame(frame, text, font, color, position, stroke_width, stroke_color, shadow, shadow_offset,
                     x_pos=None, y_pos=None, rotation=0, direction='horizontal', diagonal_angle=45, char_spacing=1.0):
    """在单帧图片上添加文字"""
    img_width, img_height = frame.size

    # 创建临时图层来绘制文字
    temp_draw = ImageDraw.Draw(frame)

    # 根据方向计算文字尺寸
    if direction == 'vertical':
        # 竖排：计算总高度
        chars = list(text)
        bbox = temp_draw.textbbox((0, 0), 'A', font=font)
        char_height = bbox[3] - bbox[1]
        text_width = max([temp_draw.textbbox((0, 0), c, font=font)[2] - temp_draw.textbbox((0, 0), c, font=font)[0] for c in chars])
        text_height = char_height * len(chars) * 1.2 * char_spacing
    elif direction == 'diagonal':
        # 斜排：计算对角线长度
        chars = list(text)
        bbox = temp_draw.textbbox((0, 0), 'A', font=font)
        char_size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        diagonal_length = char_size * len(chars) * 0.8 * char_spacing
        import math
        angle_rad = math.radians(diagonal_angle)
        text_width = abs(diagonal_length * math.cos(angle_rad)) + char_size
        text_height = abs(diagonal_length * math.sin(angle_rad)) + char_size
    else:
        # 横排：正常计算
        bbox = temp_draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

    # 创建足够大的透明图层
    padding = int(max(text_width, text_height) * 2)
    text_layer = Image.new('RGBA', (padding, padding), (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_layer)

    # 在图层中心绘制文字
    center_x = padding // 2
    center_y = padding // 2

    # 根据方向绘制文字
    if direction == 'vertical':
        # 竖排：每个字符单独绘制
        chars = list(text)
        bbox = text_draw.textbbox((0, 0), 'A', font=font)
        char_height = bbox[3] - bbox[1]
        line_height = char_height * 1.2 * char_spacing
        total_height = line_height * len(chars)
        start_y = center_y - total_height / 2

        for i, char in enumerate(chars):
            char_bbox = text_draw.textbbox((0, 0), char, font=font)
            char_width = char_bbox[2] - char_bbox[0]
            char_x = center_x - char_width // 2
            char_y = int(start_y + i * line_height)

            if shadow:
                text_draw.text((char_x + shadow_offset, char_y + shadow_offset), char, font=font, fill='rgba(0,0,0,128)')
            if stroke_width > 0:
                text_draw.text((char_x, char_y), char, font=font, fill=color, stroke_width=stroke_width, stroke_fill=stroke_color)
            else:
                text_draw.text((char_x, char_y), char, font=font, fill=color)

    elif direction == 'diagonal':
        # 斜排：沿对角线排列
        import math
        chars = list(text)
        bbox = text_draw.textbbox((0, 0), 'A', font=font)
        char_size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        char_spacing_px = char_size * 0.8 * char_spacing
        angle_rad = math.radians(diagonal_angle)

        for i, char in enumerate(chars):
            offset = (i - (len(chars) - 1) / 2) * char_spacing_px
            char_x = int(center_x + offset * math.cos(angle_rad))
            char_y = int(center_y + offset * math.sin(angle_rad))

            char_bbox = text_draw.textbbox((0, 0), char, font=font)
            char_width = char_bbox[2] - char_bbox[0]
            char_height = char_bbox[3] - char_bbox[1]
            char_x -= char_width // 2
            char_y -= char_height // 2

            if shadow:
                text_draw.text((char_x + shadow_offset, char_y + shadow_offset), char, font=font, fill='rgba(0,0,0,128)')
            if stroke_width > 0:
                text_draw.text((char_x, char_y), char, font=font, fill=color, stroke_width=stroke_width, stroke_fill=stroke_color)
            else:
                text_draw.text((char_x, char_y), char, font=font, fill=color)

    else:
        # 横排：默认方式
        text_x = center_x - text_width // 2
        text_y = center_y - text_height // 2

        if shadow:
            text_draw.text((text_x + shadow_offset, text_y + shadow_offset), text, font=font, fill='rgba(0,0,0,128)')
        if stroke_width > 0:
            text_draw.text((text_x, text_y), text, font=font, fill=color, stroke_width=stroke_width, stroke_fill=stroke_color)
        else:
            text_draw.text((text_x, text_y), text, font=font, fill=color)

    # 旋转文字图层
    if rotation != 0:
        text_layer = text_layer.rotate(rotation, expand=True, resample=Image.BICUBIC)

    # 计算粘贴位置
    if x_pos is not None and y_pos is not None:
        # 使用自定义位置（作为文字中心点）
        paste_x = int(x_pos - text_layer.width // 2)
        paste_y = int(y_pos - text_layer.height // 2)
    else:
        # 使用预设位置
        margin = 20
        if position == 'top':
            paste_x = (img_width - text_layer.width) // 2
            paste_y = margin
        elif position == 'center':
            paste_x = (img_width - text_layer.width) // 2
            paste_y = (img_height - text_layer.height) // 2
        elif position == 'bottom':
            paste_x = (img_width - text_layer.width) // 2
            paste_y = img_height - text_layer.height - margin
        elif position == 'top-left':
            paste_x = margin
            paste_y = margin
        elif position == 'top-right':
            paste_x = img_width - text_layer.width - margin
            paste_y = margin
        elif position == 'bottom-left':
            paste_x = margin
            paste_y = img_height - text_layer.height - margin
        elif position == 'bottom-right':
            paste_x = img_width - text_layer.width - margin
            paste_y = img_height - text_layer.height - margin
        else:
            paste_x = (img_width - text_layer.width) // 2
            paste_y = img_height - text_layer.height - margin

    # 粘贴文字图层到原图
    frame.paste(text_layer, (paste_x, paste_y), text_layer)

    return frame

@app.route('/add_text', methods=['POST'])
def add_text():
    """添加文字API"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    text = request.form.get('text', '')
    if not text:
        return Response('请输入文字', status=400)

    # 获取参数
    font_size = int(request.form.get('font_size', 40))
    color = request.form.get('color', 'white')
    position = request.form.get('position', 'bottom')
    stroke_width = int(request.form.get('stroke_width', 0))
    stroke_color = request.form.get('stroke_color', 'black')
    shadow = request.form.get('shadow', 'false').lower() == 'true'
    shadow_offset = int(request.form.get('shadow_offset', 2))

    # 新增参数
    font_path = request.form.get('font_path', None)
    x_pos = request.form.get('x_pos', None)
    y_pos = request.form.get('y_pos', None)
    rotation = float(request.form.get('rotation', 0))

    # 转换坐标为数字
    if x_pos is not None and x_pos != '':
        x_pos = float(x_pos)
    else:
        x_pos = None

    if y_pos is not None and y_pos != '':
        y_pos = float(y_pos)
    else:
        y_pos = None

    # 保存上传文件
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    text_filename = f"text_{original_filename}"
    text_path = os.path.join(app.config['COMPRESSED_FOLDER'], text_filename)

    try:
        add_text_to_image(upload_path, text_path, text, font_size, color, position,
                         stroke_width, stroke_color, shadow, shadow_offset,
                         font_path, x_pos, y_pos, rotation)
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            text_path,
            as_attachment=True,
            download_name=f"text_{filename}"
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(text_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(text_path)
        return Response(f'添加文字失败: {str(e)}', status=500)

@app.route('/add_text_layers', methods=['POST'])
def add_text_layers():
    """添加多个文字图层API"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    layers_json = request.form.get('layers', '[]')
    try:
        layers = json.loads(layers_json)
    except:
        return Response('图层数据格式错误', status=400)

    if not layers or len(layers) == 0:
        return Response('请至少添加一个文字图层', status=400)

    # 保存上传文件
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    text_filename = f"text_{original_filename}"
    text_path = os.path.join(app.config['COMPRESSED_FOLDER'], text_filename)

    try:
        # 逐层添加文字
        current_path = upload_path
        for i, layer in enumerate(layers):
            # 如果是最后一层，输出到最终路径
            if i == len(layers) - 1:
                output_path = text_path
            else:
                # 中间层输出到临时文件
                output_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{i}_{original_filename}")

            # 提取图层参数
            text = layer.get('text', '')
            font_path = layer.get('font_path', None)
            font_size = int(layer.get('font_size', 40))
            color = layer.get('color', 'white')
            stroke_color = layer.get('stroke_color', 'black')
            rotation = float(layer.get('rotation', 0))
            effect = layer.get('effect', 'none')
            effect_speed = layer.get('effect_speed', 'normal')
            direction = layer.get('direction', 'horizontal')
            diagonal_angle = float(layer.get('diagonal_angle', 45))
            char_spacing = float(layer.get('char_spacing', 1.0))
            x_pos = float(layer.get('x_pos')) if layer.get('x_pos') is not None else None
            y_pos = float(layer.get('y_pos')) if layer.get('y_pos') is not None else None

            # 添加文字
            add_text_to_image(current_path, output_path, text, font_size, color, 'custom',
                            2, stroke_color, False, 2,
                            font_path, x_pos, y_pos, rotation, effect, effect_speed,
                            direction, diagonal_angle, char_spacing)

            # 删除上一个临时文件
            if i > 0:
                safe_remove(current_path)

            current_path = output_path

        # 删除原始上传文件
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            text_path,
            as_attachment=True,
            download_name=f"text_{filename}"
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(text_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(text_path)
        # 清理可能的临时文件
        for i in range(len(layers)):
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{i}_{original_filename}")
            safe_remove(temp_path)
        return Response(f'添加文字失败: {str(e)}', status=500)

@app.route('/get_fonts', methods=['GET'])
def get_fonts():
    """获取系统可用字体列表"""
    fonts = []

    # Windows字体目录
    font_dir = 'C:/Windows/Fonts/'

    if os.path.exists(font_dir):
        # 常用中文字体映射
        font_mapping = {
            'msyh.ttc': '微软雅黑',
            'msyhbd.ttc': '微软雅黑 Bold',
            'msyhl.ttc': '微软雅黑 Light',
            'simhei.ttf': '黑体',
            'simsun.ttc': '宋体',
            'simkai.ttf': '楷体',
            'simfang.ttf': '仿宋',
            'simli.ttf': '隶书',
            'simyou.ttf': '幼圆',
            'stxingka.ttf': '华文行楷',
            'stkaiti.ttf': '华文楷体',
            'stfangso.ttf': '华文仿宋',
            'stsong.ttf': '华文宋体',
            'stzhongs.ttf': '华文中宋',
            'stxihei.ttf': '华文细黑',
            'arial.ttf': 'Arial',
            'arialbd.ttf': 'Arial Bold',
            'times.ttf': 'Times New Roman',
            'timesbd.ttf': 'Times New Roman Bold',
            'comic.ttf': 'Comic Sans MS',
            'verdana.ttf': 'Verdana',
            'georgia.ttf': 'Georgia',
            'impact.ttf': 'Impact',
            'calibri.ttf': 'Calibri',
            'calibrib.ttf': 'Calibri Bold',
            'consola.ttf': 'Consolas',
        }

        for font_file, font_name in font_mapping.items():
            font_path = os.path.join(font_dir, font_file)
            if os.path.exists(font_path):
                fonts.append({
                    'name': font_name,
                    'file': font_file,
                    'path': font_path
                })

    # 如果没有找到任何字体，添加默认字体
    if not fonts:
        fonts.append({
            'name': '默认字体',
            'file': 'default',
            'path': 'default'
        })

    return jsonify(fonts)

def images_to_gif(image_paths, output_path, duration=500, loop=0):
    """
    多张图片合成GIF
    :param image_paths: 图片路径列表
    :param output_path: 输出GIF路径
    :param duration: 每帧持续时间（毫秒）
    :param loop: 循环次数（0表示无限循环）
    :return: 生成的GIF文件大小
    """
    frames = []
    for path in image_paths:
        with Image.open(path) as img:
            # 转换为RGB模式
            if img.mode != 'RGB':
                img = img.convert('RGB')
            frames.append(img.copy())

    if frames:
        # 保存为GIF
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=loop,
            optimize=True
        )

    return os.path.getsize(output_path)

@app.route('/images_to_gif', methods=['POST'])
def create_gif_from_images():
    """多张图片合成GIF API"""
    if 'files[]' not in request.files:
        return Response('没有选择文件', status=400)

    files = request.files.getlist('files[]')
    if len(files) < 2:
        return Response('至少需要2张图片', status=400)

    duration = int(request.form.get('duration', 500))
    loop = int(request.form.get('loop', 0))

    # 保存上传的图片
    uploaded_paths = []
    timestamp = str(int(time.time()))

    try:
        for i, file in enumerate(files):
            if file and allowed_file(file.filename):
                ext = os.path.splitext(file.filename)[1]
                filename = f"{timestamp}_{i}{ext}"
                upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(upload_path)
                uploaded_paths.append(upload_path)

        if len(uploaded_paths) < 2:
            raise ValueError('有效图片少于2张')

        # 生成GIF
        output_filename = f"generated_{timestamp}.gif"
        output_path = os.path.join(app.config['COMPRESSED_FOLDER'], output_filename)
        images_to_gif(uploaded_paths, output_path, duration, loop)

        # 清理上传的图片
        for path in uploaded_paths:
            safe_remove(path)

        # 发送文件
        response = send_file(
            output_path,
            as_attachment=True,
            download_name=output_filename
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(output_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        # 清理临时文件
        for path in uploaded_paths:
            safe_remove(path)
        return Response(f'生成GIF失败: {str(e)}', status=500)

def change_gif_speed(input_path, output_path, speed_factor):
    """
    调整GIF播放速度
    :param input_path: 输入GIF路径
    :param output_path: 输出GIF路径
    :param speed_factor: 速度倍数 (0.5 = 慢速, 2.0 = 快速)
    :return: 处理后的文件大小
    """
    with Image.open(input_path) as img:
        if not getattr(img, 'is_animated', False):
            return Response('只支持GIF动画', status=400)

        frames = []
        durations = []

        try:
            while True:
                frame = img.copy()
                frames.append(frame)

                # 调整持续时间（速度越快，持续时间越短）
                original_duration = img.info.get('duration', 100)
                new_duration = int(original_duration / speed_factor)
                # 确保持续时间至少为10ms
                new_duration = max(10, new_duration)
                durations.append(new_duration)

                img.seek(img.tell() + 1)
        except EOFError:
            pass

        # 保存GIF
        if frames:
            frames[0].save(
                output_path,
                save_all=True,
                append_images=frames[1:],
                optimize=True,
                duration=durations,
                loop=img.info.get('loop', 0)
            )

    return os.path.getsize(output_path)


def remove_text_from_image(input_path, output_path, mask_coords, strength=7):
    """
    移除图片中的文字
    :param input_path: 输入文件路径
    :param output_path: 输出文件路径
    :param mask_coords: 文字区域坐标 [(x1,y1,x2,y2), ...]
    :param strength: 修复强度（半径）
    :return: 处理后的文件大小
    """
    file_ext = os.path.splitext(input_path)[1].lower()

    with Image.open(input_path) as img:
        # 处理GIF动画
        if file_ext == '.gif' and getattr(img, 'is_animated', False):
            frames = []
            durations = []

            try:
                while True:
                    frame = img.copy()
                    # 转换为OpenCV格式
                    frame_cv = cv2.cvtColor(np.array(frame.convert('RGB')), cv2.COLOR_RGB2BGR)

                    # 创建mask（使用用户框选的区域）
                    mask = np.zeros(frame_cv.shape[:2], dtype=np.uint8)
                    for (x1, y1, x2, y2) in mask_coords:
                        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

                    # 修复
                    if np.any(mask > 0):
                        inpainted = cv2.inpaint(frame_cv, mask, strength, cv2.INPAINT_NS)
                        frame_pil = Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))
                    else:
                        frame_pil = frame

                    frames.append(frame_pil)
                    durations.append(img.info.get('duration', 100))
                    img.seek(img.tell() + 1)
            except EOFError:
                pass

            # 保存GIF
            if frames:
                p_frames = []
                for frame in frames:
                    if frame.mode != 'P':
                        frame = frame.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=256)
                    p_frames.append(frame)

                p_frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=p_frames[1:],
                    optimize=True,
                    duration=durations,
                    loop=img.info.get('loop', 0)
                )
        else:
            # 处理静态图片
            img_cv = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)

            # 创建mask（使用用户框选的区域）
            mask = np.zeros(img_cv.shape[:2], dtype=np.uint8)
            for (x1, y1, x2, y2) in mask_coords:
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

            # 修复
            if np.any(mask > 0):
                inpainted = cv2.inpaint(img_cv, mask, strength, cv2.INPAINT_NS)
                result = Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))
            else:
                result = img

            # 保存
            result.save(output_path, quality=95, optimize=True)

    return os.path.getsize(output_path)

def create_text_mask(img_cv, mask_coords=None):
    """
    创建文字区域的mask
    :param img_cv: OpenCV格式的图片
    :param mask_coords: 指定的文字区域坐标
    :return: mask图像
    """
    mask = np.zeros(img_cv.shape[:2], dtype=np.uint8)

    if mask_coords:
        # 使用指定的坐标
        for x1, y1, x2, y2 in mask_coords:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    else:
        # 改进的文字检测算法
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

        # 使用自适应阈值检测文字
        # 检测白色文字（高亮区域）
        _, thresh_white = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)

        # 检测黑色文字（暗色区域）
        _, thresh_black = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY_INV)

        # 使用边缘检测辅助识别文字
        edges = cv2.Canny(gray, 50, 150)

        # 合并检测结果
        mask = cv2.bitwise_or(thresh_white, thresh_black)

        # 使用形态学操作连接文字区域
        kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        # 先闭运算连接文字笔画
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_small)

        # 再膨胀扩大文字区域
        mask = cv2.dilate(mask, kernel_large, iterations=2)

        # 去除小噪点
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)

        # 过滤掉太小的区域（可能是噪点）
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(mask)

        for contour in contours:
            area = cv2.contourArea(contour)
            # 只保留面积在合理范围内的区域
            if 50 < area < img_cv.shape[0] * img_cv.shape[1] * 0.3:
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)

        mask = filtered_mask

        # 形态学操作，连接文字区域
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask

@app.route('/remove_text', methods=['POST'])
def remove_text_route():
    """去文字API"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    # 获取mask坐标（必需）
    mask_coords_str = request.form.get('mask_coords', '')
    mask_coords = None
    if mask_coords_str:
        try:
            # 格式: "x1,y1,x2,y2;x1,y1,x2,y2"
            coords_list = []
            for coord_str in mask_coords_str.split(';'):
                coords = [int(float(x)) for x in coord_str.split(',')]
                if len(coords) == 4:
                    coords_list.append(tuple(coords))
            mask_coords = coords_list if coords_list else None
        except:
            pass

    if not mask_coords:
        return Response('请框选要去除的文字区域', status=400)

    # 获取修复强度
    strength = int(request.form.get('strength', 7))

    # 保存上传文件
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    removed_filename = f"removed_{original_filename}"
    removed_path = os.path.join(app.config['COMPRESSED_FOLDER'], removed_filename)

    try:
        remove_text_from_image(upload_path, removed_path, mask_coords, strength)
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            removed_path,
            as_attachment=True,
            download_name=f"去文字_{filename}"
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(removed_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(removed_path)
        return Response(f'去文字失败: {str(e)}', status=500)

def remove_background(input_path, output_path):
    """
    移除图片背景
    :param input_path: 输入文件路径
    :param output_path: 输出文件路径
    :return: 处理后的文件大小
    """
    if not REMBG_AVAILABLE:
        raise ImportError('rembg库未安装，请运行: pip install rembg')

    file_ext = os.path.splitext(input_path)[1].lower()

    with Image.open(input_path) as img:
        # 处理GIF动画
        if file_ext == '.gif' and getattr(img, 'is_animated', False):
            frames = []
            durations = []

            try:
                # 用于合成完整帧
                base_frame = None

                while True:
                    # 获取当前帧
                    frame = img.copy()

                    # 转换为RGBA
                    if frame.mode != 'RGBA':
                        frame = frame.convert('RGBA')

                    # 处理disposal method，合成完整帧
                    disposal = img.disposal_method if hasattr(img, 'disposal_method') else 0

                    if base_frame is None:
                        # 第一帧
                        base_frame = frame.copy()
                    else:
                        if disposal == 2:
                            # disposal=2: 恢复到背景色，不叠加
                            base_frame = frame.copy()
                        elif disposal == 1:
                            # disposal=1: 保留前一帧，叠加新帧
                            base_frame.paste(frame, (0, 0), frame)
                        else:
                            # disposal=0 或其他: 直接替换
                            base_frame = frame.copy()

                    # 移除背景（使用合成后的完整帧）
                    frame_no_bg = rembg_remove(base_frame)

                    frames.append(frame_no_bg)
                    durations.append(img.info.get('duration', 100))
                    img.seek(img.tell() + 1)
            except EOFError:
                pass

            # 保存为GIF
            if frames:
                # 转换为P模式，保留透明度
                p_frames = []
                for frame in frames:
                    # 确保是RGBA模式
                    if frame.mode != 'RGBA':
                        frame = frame.convert('RGBA')
                    # 转换为P模式，使用ADAPTIVE调色板
                    p_frame = frame.convert('P', palette=Image.ADAPTIVE, colors=255)
                    p_frames.append(p_frame)

                p_frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=p_frames[1:],
                    optimize=False,  # 不优化，避免重影
                    duration=durations,
                    loop=img.info.get('loop', 0),
                    disposal=2,  # 使用disposal=2，每帧恢复背景
                    transparency=255  # 设置透明色索引
                )
        else:
            # 处理静态图片
            output_img = rembg_remove(img)

            # 保存为PNG以保留透明度
            if not output_path.lower().endswith('.png'):
                output_path = os.path.splitext(output_path)[0] + '.png'

            output_img.save(output_path, 'PNG', optimize=True)

    return os.path.getsize(output_path)

@app.route('/remove_background', methods=['POST'])
def remove_background_route():
    """去背景API"""
    if not REMBG_AVAILABLE:
        return Response('去背景功能需要安装rembg库', status=500)

    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    # 保存上传文件
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    nobg_filename = f"nobg_{timestamp}.png"  # 默认输出PNG
    if ext.lower() == '.gif':
        nobg_filename = f"nobg_{timestamp}.gif"

    nobg_path = os.path.join(app.config['COMPRESSED_FOLDER'], nobg_filename)

    try:
        remove_background(upload_path, nobg_path)
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            nobg_path,
            as_attachment=True,
            download_name=nobg_filename
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(nobg_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(nobg_path)
        return Response(f'去背景失败: {str(e)}', status=500)

def video_to_gif(input_path, output_path, fps=10, scale=1.0, start_time=0, end_time=None, quality=85):
    """
    视频转GIF
    :param input_path: 输入视频路径
    :param output_path: 输出GIF路径
    :param fps: 目标帧率
    :param scale: 缩放比例
    :param start_time: 开始时间（秒）
    :param end_time: 结束时间（秒），None表示到视频结尾
    :param quality: 质量（影响颜色数量）
    :return: 生成的GIF文件大小
    """
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise ValueError('无法打开视频文件')

    # 获取视频信息
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps if video_fps > 0 else 0

    # 计算帧间隔
    frame_interval = int(video_fps / fps) if fps > 0 else 1

    # 计算开始和结束帧
    start_frame = int(start_time * video_fps)
    if end_time is None:
        end_frame = total_frames
    else:
        end_frame = min(int(end_time * video_fps), total_frames)

    frames = []
    frame_count = 0

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or cap.get(cv2.CAP_PROP_POS_FRAMES) > end_frame:
                break

            # 按间隔提取帧
            if frame_count % frame_interval == 0:
                # 转换颜色空间 BGR -> RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # 转换为PIL Image
                pil_image = Image.fromarray(frame_rgb)

                # 缩放
                if scale != 1.0:
                    new_width = int(pil_image.width * scale)
                    new_height = int(pil_image.height * scale)
                    pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

                # 转换为P模式以减小文件大小
                colors = max(32, min(256, int(256 * quality / 100)))
                pil_image = pil_image.convert('P', palette=Image.ADAPTIVE, colors=colors)

                frames.append(pil_image)

            frame_count += 1

            # 限制最大帧数（避免生成过大的GIF）
            if len(frames) >= 500:
                break

    finally:
        cap.release()

    if not frames:
        raise ValueError('未能提取任何帧')

    # 计算每帧持续时间（毫秒）
    duration = int(1000 / fps)

    # 保存为GIF
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        optimize=True,
        duration=duration,
        loop=0
    )

    return os.path.getsize(output_path)

@app.route('/video_to_gif', methods=['POST'])
def video_to_gif_route():
    """视频转GIF API"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '':
        return Response('文件无效', status=400)

    # 检查是否为视频文件
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in video_extensions:
        return Response('只支持视频格式（MP4, AVI, MOV, MKV, FLV, WMV）', status=400)

    try:
        fps = int(request.form.get('fps', 10))
        scale = float(request.form.get('scale', 100)) / 100
        start_time = float(request.form.get('start_time', 0))
        end_time_str = request.form.get('end_time', '')
        end_time = float(end_time_str) if end_time_str else None
        quality = int(request.form.get('quality', 85))

        # 参数验证
        if fps <= 0 or fps > 30:
            return Response('帧率必须在1-30之间', status=400)
        if scale <= 0 or scale > 1:
            return Response('缩放比例必须在0-100%之间', status=400)
        if start_time < 0:
            return Response('开始时间不能为负数', status=400)
        if end_time is not None and end_time <= start_time:
            return Response('结束时间必须大于开始时间', status=400)

    except ValueError:
        return Response('无效的参数', status=400)

    # 保存上传文件
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{secure_filename(file.filename)}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    output_filename = f"video2gif_{timestamp}.gif"
    output_path = os.path.join(app.config['COMPRESSED_FOLDER'], output_filename)

    try:
        video_to_gif(upload_path, output_path, fps, scale, start_time, end_time, quality)
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            output_path,
            as_attachment=True,
            download_name=output_filename
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(output_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(output_path)
        return Response(f'转换失败: {str(e)}', status=500)

def merge_gifs(gif_paths, output_path):
    """
    合并多个GIF文件
    :param gif_paths: GIF文件路径列表
    :param output_path: 输出GIF路径
    :return: 生成的GIF文件大小
    """
    all_frames = []
    all_durations = []

    for gif_path in gif_paths:
        with Image.open(gif_path) as img:
            if not getattr(img, 'is_animated', False):
                # 如果不是动画，作为单帧处理
                all_frames.append(img.copy())
                all_durations.append(100)
            else:
                try:
                    while True:
                        frame = img.copy()
                        all_frames.append(frame)
                        all_durations.append(img.info.get('duration', 100))
                        img.seek(img.tell() + 1)
                except EOFError:
                    pass

    if all_frames:
        # 转换为P模式以减小文件大小
        p_frames = []
        for frame in all_frames:
            if frame.mode != 'P':
                frame = frame.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=256)
            p_frames.append(frame)

        p_frames[0].save(
            output_path,
            save_all=True,
            append_images=p_frames[1:],
            optimize=True,
            duration=all_durations,
            loop=0
        )

    return os.path.getsize(output_path)

@app.route('/merge_gifs', methods=['POST'])
def merge_gifs_route():
    """合并多个GIF API"""
    if 'files[]' not in request.files:
        return Response('没有选择文件', status=400)

    files = request.files.getlist('files[]')
    if len(files) < 2:
        return Response('至少需要2个GIF文件', status=400)

    # 保存上传的GIF
    uploaded_paths = []
    timestamp = str(int(time.time()))

    try:
        for i, file in enumerate(files):
            if file and file.filename.lower().endswith('.gif'):
                filename = f"{timestamp}_{i}.gif"
                upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(upload_path)
                uploaded_paths.append(upload_path)

        if len(uploaded_paths) < 2:
            raise ValueError('有效GIF文件少于2个')

        # 合并GIF
        output_filename = f"merged_{timestamp}.gif"
        output_path = os.path.join(app.config['COMPRESSED_FOLDER'], output_filename)
        merge_gifs(uploaded_paths, output_path)

        # 清理上传的文件
        for path in uploaded_paths:
            safe_remove(path)

        # 发送文件
        response = send_file(
            output_path,
            as_attachment=True,
            download_name=output_filename
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(output_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        # 清理临时文件
        for path in uploaded_paths:
            safe_remove(path)
        return Response(f'合并GIF失败: {str(e)}', status=500)

@app.route('/merge_images', methods=['POST'])
def merge_images_route():
    """合并多个图片（支持GIF、PNG、JPG等）API"""
    if 'files[]' not in request.files:
        return Response('没有选择文件', status=400)

    files = request.files.getlist('files[]')
    if len(files) < 2:
        return Response('至少需要2个图片文件', status=400)

    # 获取画布尺寸和图层配置
    canvas_width = int(request.form.get('canvas_width', 800))
    canvas_height = int(request.form.get('canvas_height', 600))
    layers_json = request.form.get('layers', '[]')
    layers = json.loads(layers_json)

    # 保存上传的文件
    uploaded_paths = []
    timestamp = str(int(time.time()))

    try:
        for i, file in enumerate(files):
            if file and file.filename:
                ext = os.path.splitext(file.filename)[1].lower()
                filename = f"{timestamp}_{i}{ext}"
                upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(upload_path)
                uploaded_paths.append(upload_path)

        if len(uploaded_paths) < 2:
            raise ValueError('有效图片文件少于2个')

        # 检查是否有GIF文件
        has_gif = any(path.lower().endswith('.gif') for path in uploaded_paths)

        # 合并图片
        if has_gif:
            output_filename = f"merged_{timestamp}.gif"
            output_ext = '.gif'
        else:
            output_filename = f"merged_{timestamp}.png"
            output_ext = '.png'

        output_path = os.path.join(app.config['COMPRESSED_FOLDER'], output_filename)
        merge_images_with_layers(uploaded_paths, output_path, canvas_width, canvas_height, layers, has_gif)

        # 清理上传的文件
        for path in uploaded_paths:
            safe_remove(path)

        # 发送文件
        response = send_file(
            output_path,
            as_attachment=True,
            download_name=output_filename
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(output_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        # 清理临时文件
        for path in uploaded_paths:
            safe_remove(path)
        return Response(f'合成图片失败: {str(e)}', status=500)

def merge_images_with_layers(image_paths, output_path, canvas_width, canvas_height, layers, is_gif_output):
    """
    合并多个图片到指定画布，支持自定义位置和大小
    :param image_paths: 图片路径列表
    :param output_path: 输出文件路径
    :param canvas_width: 画布宽度
    :param canvas_height: 画布高度
    :param layers: 图层配置列表 [{'index': 0, 'x': 0, 'y': 0, 'width': 100, 'height': 100}, ...]
    :param is_gif_output: 是否输出GIF
    """
    # 加载所有图片
    images = []
    for path in image_paths:
        img = Image.open(path)
        images.append(img)

    # 创建图层索引映射
    layer_map = {layer['index']: layer for layer in layers}

    if is_gif_output:
        # 如果有GIF，需要处理动画
        # 获取所有GIF的帧数
        max_frames = 1
        gif_indices = []

        for i, img in enumerate(images):
            if img.format == 'GIF' and hasattr(img, 'n_frames'):
                max_frames = max(max_frames, img.n_frames)
                gif_indices.append(i)

        # 生成每一帧
        output_frames = []
        output_durations = []

        for frame_idx in range(max_frames):
            # 创建画布
            canvas = Image.new('RGBA', (canvas_width, canvas_height), (255, 255, 255, 0))

            # 按图层顺序合成
            for i, img in enumerate(images):
                if i not in layer_map:
                    continue

                layer = layer_map[i]

                # 获取当前帧
                if img.format == 'GIF' and hasattr(img, 'n_frames'):
                    frame_num = frame_idx % img.n_frames
                    img.seek(frame_num)
                    current_frame = img.copy().convert('RGBA')
                    duration = img.info.get('duration', 100)
                else:
                    current_frame = img.convert('RGBA')
                    duration = 100

                # 处理负数宽高（翻转）
                width = layer['width']
                height = layer['height']
                x = layer['x']
                y = layer['y']

                # 调整大小
                abs_width = abs(width)
                abs_height = abs(height)
                resized = current_frame.resize((abs_width, abs_height), Image.Resampling.LANCZOS)

                # 翻转处理
                if width < 0:
                    resized = resized.transpose(Image.FLIP_LEFT_RIGHT)
                    x = x + width
                if height < 0:
                    resized = resized.transpose(Image.FLIP_TOP_BOTTOM)
                    y = y + height

                # 粘贴到画布（只粘贴在画布范围内的部分）
                canvas.paste(resized, (x, y), resized)

            # 转换为P模式以减小文件大小
            canvas_rgb = canvas.convert('RGB')
            canvas_p = canvas_rgb.convert('P', palette=Image.ADAPTIVE, colors=256)
            output_frames.append(canvas_p)
            output_durations.append(duration)

        # 保存GIF
        output_frames[0].save(
            output_path,
            save_all=True,
            append_images=output_frames[1:],
            optimize=True,
            duration=output_durations,
            loop=0
        )

    else:
        # 静态图片合成
        canvas = Image.new('RGBA', (canvas_width, canvas_height), (255, 255, 255, 0))

        # 按图层顺序合成
        for i, img in enumerate(images):
            if i not in layer_map:
                continue

            layer = layer_map[i]

            # 转换为RGBA
            current_img = img.convert('RGBA')

            # 处理负数宽高（翻转）
            width = layer['width']
            height = layer['height']
            x = layer['x']
            y = layer['y']

            # 调整大小
            abs_width = abs(width)
            abs_height = abs(height)
            resized = current_img.resize((abs_width, abs_height), Image.Resampling.LANCZOS)

            # 翻转处理
            if width < 0:
                resized = resized.transpose(Image.FLIP_LEFT_RIGHT)
                x = x + width
            if height < 0:
                resized = resized.transpose(Image.FLIP_TOP_BOTTOM)
                y = y + height

            # 粘贴到画布（只粘贴在画布范围内的部分）
            canvas.paste(resized, (x, y), resized)

        # 保存PNG
        canvas.save(output_path, 'PNG', optimize=True)

    # 关闭所有图片
    for img in images:
        img.close()

@app.route('/change_speed', methods=['POST'])
def change_speed():
    """GIF变速API"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    # 检查是否为GIF
    if not file.filename.lower().endswith('.gif'):
        return Response('只支持GIF格式', status=400)

    try:
        speed_factor = float(request.form.get('speed', 1.0))
        if speed_factor <= 0 or speed_factor > 5:
            return Response('速度倍数必须在0-5之间', status=400)
    except ValueError:
        return Response('无效的速度参数', status=400)

    # 保存上传文件
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    speed_filename = f"speed_{original_filename}"
    speed_path = os.path.join(app.config['COMPRESSED_FOLDER'], speed_filename)

    try:
        change_gif_speed(upload_path, speed_path, speed_factor)
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            speed_path,
            as_attachment=True,
            download_name=f"speed_{filename}"
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(speed_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(speed_path)
        return Response(f'变速失败: {str(e)}', status=500)

@app.route('/transform', methods=['POST'])
def transform_file():
    """图片变换API（旋转、镜像）"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    operation = request.form.get('operation')
    if operation not in ['rotate_90', 'rotate_180', 'rotate_270', 'flip_horizontal', 'flip_vertical']:
        return Response('无效的操作类型', status=400)

    # 保存上传文件
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    timestamp = str(int(time.time()))
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 处理文件
    transformed_filename = f"transformed_{original_filename}"
    transformed_path = os.path.join(app.config['COMPRESSED_FOLDER'], transformed_filename)

    try:
        transform_image(upload_path, transformed_path, operation)
        safe_remove(upload_path)

        # 发送文件
        response = send_file(
            transformed_path,
            as_attachment=True,
            download_name=f"transformed_{filename}"
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(transformed_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        safe_remove(upload_path)
        safe_remove(transformed_path)
        return Response(f'处理失败: {str(e)}', status=500)

def slice_image(input_path, output_folder, grid_lines_x, grid_lines_y, crop_box=None):
    """
    切图功能：将图片按网格切割
    :param input_path: 输入图片路径
    :param output_folder: 输出文件夹
    :param grid_lines_x: X轴分割线位置列表（像素坐标）
    :param grid_lines_y: Y轴分割线位置列表（像素坐标）
    :param crop_box: 裁剪框 (left, top, right, bottom)，None表示不裁剪
    :return: 切割后的图片路径列表
    """
    with Image.open(input_path) as img:
        # 如果指定了裁剪框，先裁剪
        if crop_box:
            left, top, right, bottom = crop_box
            img = img.crop((left, top, right, bottom))

        # 确保分割线已排序
        grid_lines_x = sorted(grid_lines_x)
        grid_lines_y = sorted(grid_lines_y)

        # 添加边界（0和图片尺寸）
        if 0 not in grid_lines_x:
            grid_lines_x.insert(0, 0)
        if img.width not in grid_lines_x:
            grid_lines_x.append(img.width)

        if 0 not in grid_lines_y:
            grid_lines_y.insert(0, 0)
        if img.height not in grid_lines_y:
            grid_lines_y.append(img.height)

        # 切割图片
        sliced_images = []
        for row in range(len(grid_lines_y) - 1):
            for col in range(len(grid_lines_x) - 1):
                left = grid_lines_x[col]
                top = grid_lines_y[row]
                right = grid_lines_x[col + 1]
                bottom = grid_lines_y[row + 1]

                # 裁剪区域
                cropped = img.crop((left, top, right, bottom))

                # 保存
                filename = f"slice_{row + 1}_{col + 1}.png"
                output_path = os.path.join(output_folder, filename)
                cropped.save(output_path, 'PNG', optimize=True)
                sliced_images.append(output_path)

        return sliced_images

@app.route('/slice_image', methods=['POST'])
def slice_image_route():
    """切图API"""
    if 'file' not in request.files:
        return Response('没有选择文件', status=400)

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return Response('文件无效', status=400)

    try:
        # 获取参数
        grid_lines_x_str = request.form.get('grid_lines_x', '')
        grid_lines_y_str = request.form.get('grid_lines_y', '')
        crop_box_str = request.form.get('crop_box', '')

        # 解析分割线坐标
        grid_lines_x = [int(float(x)) for x in grid_lines_x_str.split(',') if x.strip()]
        grid_lines_y = [int(float(y)) for y in grid_lines_y_str.split(',') if y.strip()]

        # 解析裁剪框
        crop_box = None
        if crop_box_str:
            crop_coords = [int(float(c)) for c in crop_box_str.split(',')]
            if len(crop_coords) == 4:
                crop_box = tuple(crop_coords)

        if len(grid_lines_x) < 2 or len(grid_lines_y) < 2:
            return Response('至少需要2条分割线', status=400)

    except Exception as e:
        return Response(f'参数解析失败: {str(e)}', status=400)

    # 保存上传文件
    timestamp = str(int(time.time()))
    original_name = file.filename
    name_without_ext = os.path.splitext(original_name)[0]
    ext = os.path.splitext(original_name)[1]
    safe_name = secure_filename(name_without_ext)
    filename = f"{safe_name}{ext}"
    original_filename = f"{timestamp}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    file.save(upload_path)

    # 创建输出文件夹
    output_folder = os.path.join(app.config['COMPRESSED_FOLDER'], f"sliced_{timestamp}")
    os.makedirs(output_folder, exist_ok=True)

    try:
        # 切图
        sliced_images = slice_image(upload_path, output_folder, grid_lines_x, grid_lines_y, crop_box)

        # 打包成ZIP
        zip_filename = f"sliced_{timestamp}.zip"
        zip_path = os.path.join(app.config['COMPRESSED_FOLDER'], zip_filename)

        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for img_path in sliced_images:
                arcname = os.path.basename(img_path)
                zipf.write(img_path, arcname)

        # 清理临时文件
        safe_remove(upload_path)
        for img_path in sliced_images:
            safe_remove(img_path)

        # 删除临时文件夹
        try:
            os.rmdir(output_folder)
        except:
            pass

        # 发送ZIP文件
        response = send_file(
            zip_path,
            as_attachment=True,
            download_name=zip_filename
        )

        # 延迟清理
        def delayed_cleanup():
            time.sleep(5)
            safe_remove(zip_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()
        return response

    except Exception as e:
        # 清理临时文件
        safe_remove(upload_path)
        try:
            for img_path in sliced_images:
                safe_remove(img_path)
            os.rmdir(output_folder)
        except:
            pass
        return Response(f'切图失败: {str(e)}', status=500)

@app.route('/batch_compress', methods=['POST'])
def batch_compress():
    """批量压缩图片"""
    if 'files' not in request.files:
        return Response('没有选择文件', status=400)

    files = request.files.getlist('files')

    if len(files) == 0:
        return Response('没有选择文件', status=400)

    # 获取压缩参数
    mode = request.form.get('mode', 'quality')
    quality = int(request.form.get('quality', 85))
    scale = float(request.form.get('scale', 100)) / 100
    width = request.form.get('width')
    height = request.form.get('height')
    keep_ratio = request.form.get('keep_ratio', 'true').lower() == 'true'

    # 转换width/height为整数
    if width:
        width = int(width)
    if height:
        height = int(height)

    # 创建临时文件夹用于存储压缩后的文件
    timestamp = str(int(time.time()))
    temp_folder = os.path.join(app.config['COMPRESSED_FOLDER'], f'batch_{timestamp}')
    os.makedirs(temp_folder, exist_ok=True)

    compressed_files = []
    failed_files = []

    try:
        # 处理每个文件
        for file in files:
            if file and file.filename and allowed_file(file.filename):
                try:
                    # 安全处理文件名
                    original_name = file.filename
                    name_without_ext = os.path.splitext(original_name)[0]
                    ext = os.path.splitext(original_name)[1]
                    safe_name = secure_filename(name_without_ext)
                    filename = f"{safe_name}{ext}"

                    # 保存上传的文件
                    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{filename}")
                    file.save(upload_path)

                    # 压缩文件
                    compressed_filename = f"compressed_{filename}"
                    # BMP可能会转换为JPG
                    if ext.lower() == '.bmp':
                        compressed_filename = compressed_filename.replace('.bmp', '.jpg')

                    compressed_path = os.path.join(temp_folder, compressed_filename)

                    # 执行压缩
                    compress_image(
                        upload_path,
                        compressed_path,
                        mode=mode,
                        quality=quality,
                        scale=scale,
                        width=width,
                        height=height,
                        keep_ratio=keep_ratio
                    )

                    compressed_files.append(compressed_path)

                    # 清理上传文件
                    safe_remove(upload_path)

                except Exception as e:
                    print(f"压缩文件 {file.filename} 失败: {str(e)}")
                    failed_files.append(file.filename)
                    # 清理可能存在的临时文件
                    if 'upload_path' in locals():
                        safe_remove(upload_path)

        if len(compressed_files) == 0:
            return Response('所有文件压缩失败', status=500)

        # 创建ZIP文件
        zip_filename = f'compressed_batch_{timestamp}.zip'
        zip_path = os.path.join(app.config['COMPRESSED_FOLDER'], zip_filename)

        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_path in compressed_files:
                zipf.write(file_path, os.path.basename(file_path))

        # 发送ZIP文件
        response = send_file(
            zip_path,
            as_attachment=True,
            download_name=zip_filename
        )

        # 延迟清理临时文件
        def delayed_cleanup():
            time.sleep(5)
            # 删除压缩后的文件
            for file_path in compressed_files:
                safe_remove(file_path)
            # 删除临时文件夹
            try:
                if os.path.exists(temp_folder):
                    os.rmdir(temp_folder)
            except:
                pass
            # 删除ZIP文件
            safe_remove(zip_path)

        threading.Thread(target=delayed_cleanup, daemon=True).start()

        return response

    except Exception as e:
        # 清理所有临时文件
        for file_path in compressed_files:
            safe_remove(file_path)
        try:
            if os.path.exists(temp_folder):
                os.rmdir(temp_folder)
        except:
            pass
        return Response(f'批量压缩失败: {str(e)}', status=500)

@app.route('/cleanup')
def cleanup():
    """清理旧文件"""
    current_time = time.time()
    cleaned = 0
    for folder in [app.config['UPLOAD_FOLDER'], app.config['COMPRESSED_FOLDER']]:
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            if os.path.isfile(file_path):
                if current_time - os.path.getmtime(file_path) > 3600:  # 1小时后清理
                    if safe_remove(file_path):
                        cleaned += 1
    return f'清理完成，已删除 {cleaned} 个文件'

if __name__ == '__main__':
    # 确保文件夹存在
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['COMPRESSED_FOLDER'], exist_ok=True)

    app.run(debug=True, host='0.0.0.0', port=5000)
