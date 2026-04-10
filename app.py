import sys
import subprocess
import os
import warnings
import traceback

warnings.filterwarnings('ignore')

def is_running_in_streamlit():
    """检查是否在 Streamlit 环境中运行"""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except:
        return False

# 如果不是在 Streamlit 中运行，则自动重启
if not is_running_in_streamlit() and __name__ == "__main__":
    print("检测到直接运行，正在启动 Streamlit...")
    try:
        # 获取当前文件的绝对路径
        current_file = os.path.abspath(__file__)

        # 使用当前 Python 解释器启动 streamlit
        result = subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            current_file
        ] + sys.argv[1:])

        sys.exit(result.returncode)
    except Exception as e:
        print(f"错误: 无法自动启动 Streamlit: {e}")
        print("\n请使用以下命令运行:")
        print("streamlit run", os.path.basename(__file__))
        input("按 Enter 键退出...")
        sys.exit(1)

# ============================
# 以下是正常的 Streamlit 应用代码
# ============================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
import pickle

# 设置中文字体为宋体，英文字体为Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

# 为中文文本单独设置字体
plt.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'KaiTi', 'FangSong']

# 设置数学公式字体
plt.rcParams['mathtext.fontset'] = 'stix'

# 设置图表样式
sns.set_style("whitegrid")
sns.set_palette("husl")

# 设置页面配置
st.set_page_config(
    page_title="水生生物环境响应预测系统",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2ca02c;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        font-weight: bold;
        border-bottom: 2px solid #2ca02c;
        padding-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #ff7f0e;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #17a2b8;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)
class AquaticDataProcessor:
    """水生生物数据处理器"""

    def __init__(self):
        self.df = None
        self.processed_df = None
        self.original_sheets = {}
        self.column_mapping = {}

    def load_excel_with_sheets(self, uploaded_file):
        """加载包含多个工作表的Excel文件"""
        try:
            if uploaded_file.name.endswith('.xlsx'):
                # 读取所有工作表
                xls = pd.ExcelFile(uploaded_file)
                sheet_names = xls.sheet_names

                all_data = []
                for sheet in sheet_names:
                    try:
                        df_sheet = pd.read_excel(xls, sheet_name=sheet)
                        df_sheet['数据来源'] = sheet
                        all_data.append(df_sheet)
                        self.original_sheets[sheet] = df_sheet.copy()
                    except Exception as e:
                        st.warning(f"读取工作表 '{sheet}' 时出错: {e}")

                if all_data:
                    self.df = pd.concat(all_data, ignore_index=True)
                    st.markdown(f'<div class="success-box">✅ 成功加载{len(all_data)}个工作表，总数据形状: {self.df.shape}</div>', unsafe_allow_html=True)
                    return self.df, sheet_names
                else:
                    st.error("没有成功加载任何工作表数据")
                    return None, []

            elif uploaded_file.name.endswith('.csv'):
                self.df = pd.read_csv(uploaded_file)
                self.df['数据来源'] = 'CSV文件'
                st.markdown(f'<div class="success-box">✅ 成功加载CSV数据，数据形状: {self.df.shape}</div>', unsafe_allow_html=True)
                return self.df, ['CSV文件']
            else:
                st.error("不支持的文件格式，请上传Excel或CSV文件")
                return None, []
        except Exception as e:
            st.error(f"加载数据失败: {e}")
            st.code(traceback.format_exc())
            return None, []

    def standardize_columns(self):
        """标准化列名，处理不同表格的列名差异"""
        if self.df is None or self.df.empty:
            st.error("没有可用的数据")
            return None

        df = self.df.copy()

        # 显示原始列名以便调试
        st.markdown('<div class="info-box">📋 原始文件中的列名: {}</div>'.format(df.columns.tolist()), unsafe_allow_html=True)

        # 更宽松的列名映射
        column_mapping = {
            '时间': ['时间', '时间(h)', '时间(小时)', 'Time', 'time', '实验时间', '时长'],
            '温度': ['温度', '温度(℃)', '温度°C', 'Temperature', 'temp', '水温'],
            '盐度': ['盐度', '盐度(‰)', '盐度‰', 'Salinity', 'sal'],
            '栖息环境': ['栖息环境', '环境', 'Environment', 'env', '水质环境'],
            '物种类别': ['物种类别', '类别', 'Category', 'category', '生物类别', '种类'],
            '物种': ['物种', '物种名称', '物种名', 'Species', 'species', '生物名称', '名称'],
            'TN': ['TN', 'TN值', 'TN(mg/L)', '总氮', 'total_nitrogen', '氮含量'],
            'TP': ['TP', 'TP值', 'TP(mg/L)', '总磷', 'total_phosphorus', '磷含量'],
            'TSS': ['TSS', 'TSS值', 'TSS(mg/L)', '总悬浮固体', 'total_suspended_solids', '悬浮物']
        }

        # 创建一个反向映射以便调试
        found_mappings = {}

        # 先处理精确匹配
        for new_name, possible_names in column_mapping.items():
            for col in df.columns:
                if col in possible_names:
                    found_mappings[col] = new_name
                    break

        # 如果没有精确匹配，尝试部分匹配
        remaining_cols = [col for col in df.columns if col not in found_mappings]
        for col in remaining_cols:
            col_lower = col.lower()
            for new_name, possible_names in column_mapping.items():
                for possible in possible_names:
                    if possible.lower() in col_lower or col_lower in possible.lower():
                        found_mappings[col] = new_name
                        st.markdown(f'<div class="info-box">🔄 将列 "{col}" 映射为 "{new_name}"</div>', unsafe_allow_html=True)
                        break
                if col in found_mappings:
                    break

        # 重命名列
        if found_mappings:
            df = df.rename(columns=found_mappings)
            st.markdown(f'<div class="success-box">✅ 列名标准化完成，当前列名: {df.columns.tolist()}</div>', unsafe_allow_html=True)

        # 检查和处理重复的列名
        duplicate_cols = df.columns[df.columns.duplicated()].tolist()
        if duplicate_cols:
            st.markdown(f'<div class="warning-box">⚠️ 发现重复的列名: {duplicate_cols}</div>', unsafe_allow_html=True)
            # 删除重复的列，只保留第一个
            df = df.loc[:, ~df.columns.duplicated()]
            st.markdown(f'<div class="info-box">📋 去重后列名: {df.columns.tolist()}</div>', unsafe_allow_html=True)

        # 检查必要的列
        required_cols = ['时间', '温度', '栖息环境', '物种', '物种类别']
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            st.markdown(f'<div class="warning-box">⚠️ 缺少必要的列: {missing_cols}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-box">📋 当前列名: {df.columns.tolist()}</div>', unsafe_allow_html=True)

            # 尝试从物种名称推断物种类别
            if '物种类别' in missing_cols and '物种' in df.columns:
                st.markdown('<div class="info-box">🔍 尝试从物种名称推断物种类别...</div>', unsafe_allow_html=True)
                # 创建物种类别映射
                category_mapping = {
                    '牡蛎蛎蛎蛎蛎蛎蛎蛎': '贝类', '贻贝': '贝类', '蚌': '贝类',
                    '藻': '藻类', '蕨蕨蕨蕨蕨蕨蕨蕨藻': '藻类',
                    '海马齿': '牧草', '牧草': '牧草'
                }

                def infer_category(species):
                    if pd.isna(species):
                        return '未知'
                    species_str = str(species)
                    for key, value in category_mapping.items():
                        if key in species_str:
                            return value
                    return '其他'

                df['物种类别'] = df['物种'].apply(infer_category)
                st.markdown(f'<div class="info-box">✅ 推断的物种类别: {df["物种类别"].unique().tolist()}</div>', unsafe_allow_html=True)

            # 重新检查缺失列
            missing_cols = [col for col in required_cols if col not in df.columns]

            if missing_cols:
                st.error(f"仍然缺少必要的列: {missing_cols}")
                return None

        return df

    def safe_time_conversion(self, time_series):
        """安全地转换时间序列"""
        try:
            result = []
            conversion_errors = []

            for idx, val in enumerate(time_series):
                try:
                    # 如果已经是数值，直接使用
                    if pd.isna(val):
                        result.append(np.nan)
                    elif isinstance(val, (int, float, np.integer, np.floating)):
                        result.append(int(float(val)))
                    else:
                        # 转换为字符串并清理
                        time_str = str(val)

                        # 检查是否是列名"时间"
                        if time_str == '时间' or time_str.lower() == 'time':
                            result.append(np.nan)
                            conversion_errors.append(f"索引 {idx}: 发现列名 '{val}'，已标记为NaN")
                            continue

                        # 去除常见的时间单位
                        time_str = time_str.replace('h', '').replace('小时', '').replace('H', '')
                        # 去除空格
                        time_str = time_str.strip()

                        # 如果字符串为空，设为NaN
                        if not time_str or time_str.lower() in ['nan', 'na', 'n/a', '', 'null', '未测量']:
                            result.append(np.nan)
                        else:
                            # 尝试转换为浮点数，然后取整
                            time_float = float(time_str)
                            result.append(int(time_float))
                except Exception as e:
                    conversion_errors.append(f"索引 {idx}: '{val}' -> {e}")
                    result.append(np.nan)

            # 确保结果长度与输入相同
            if len(result) != len(time_series):
                st.error(f"长度不匹配: 结果长度({len(result)}) != 输入长度({len(time_series)})")
                # 填充缺失的值
                while len(result) < len(time_series):
                    result.append(np.nan)
                # 截断多余的值
                result = result[:len(time_series)]

            # 如果有转换错误，显示警告
            if conversion_errors:
                st.markdown(f'<div class="warning-box">⚠️ 时间转换中发现 {len(conversion_errors)} 个错误</div>', unsafe_allow_html=True)
                if len(conversion_errors) <= 5:  # 只显示前5个错误
                    for error in conversion_errors[:5]:
                        st.write(f"  - {error}")

            return pd.Series(result, index=time_series.index)

        except Exception as e:
            st.error(f"时间转换函数出错: {e}")
            # 返回一个相同长度的NaN序列
            return pd.Series([np.nan] * len(time_series), index=time_series.index)

    def preprocess_data(self):
        """数据预处理"""
        if self.df is None or self.df.empty:
            st.error("没有可用的数据")
            return None

        df = self.standardize_columns()
        if df is None:
            return None

        st.markdown('<div class="info-box">🚀 开始数据预处理...</div>', unsafe_allow_html=True)

        # 记录初始行数
        initial_rows = len(df)

        try:
            # 1. 处理时间列
            if '时间' in df.columns:
                st.markdown('<div class="info-box">⏰ 处理时间列...</div>', unsafe_allow_html=True)

                # 修复：确保我们获取的是Series而不是DataFrame
                time_col = df['时间']
                if isinstance(time_col, pd.DataFrame):
                    st.markdown('<div class="warning-box">⚠️ "时间"列存在多个重复列，将使用第一个</div>',
                                unsafe_allow_html=True)
                    time_col = time_col.iloc[:, 0]

                # 检查是否有列名混在数据中
                if hasattr(time_col, 'dtype') and time_col.dtype == 'object':
                    # 统计"时间"字符串出现的次数
                    time_str_count = (time_col.astype(str).str.strip() == '时间').sum()
                    if time_str_count > 0:
                        st.markdown(
                            f'<div class="warning-box">⚠️ 发现 {time_str_count} 行时间列包含列名"时间"，这些行将被删除</div>',
                            unsafe_allow_html=True)

                # 使用安全的时间转换函数
                df['时间'] = self.safe_time_conversion(time_col)

                # 删除时间转换失败的行
                before_drop = len(df)
                df = df.dropna(subset=['时间'])
                after_drop = len(df)
                dropped_rows = before_drop - after_drop

                if dropped_rows > 0:
                    st.markdown(f'<div class="warning-box">⚠️ 删除了 {dropped_rows} 行时间转换失败的数据</div>',
                                unsafe_allow_html=True)

                if len(df) == 0:
                    st.error("时间列中没有有效数据，请检查数据格式")
                    return None

                # 确保时间列是整数类型
                df['时间'] = df['时间'].astype(int)
                st.markdown(f'<div class="info-box">✅ 时间处理完成，有效值数量: {df["时间"].notna().sum()}</div>',
                            unsafe_allow_html=True)

            # 2. 处理温度列
            if '温度' in df.columns:
                st.markdown('<div class="info-box">🌡️ 处理温度列...</div>', unsafe_allow_html=True)

                def safe_parse_temperature(temp):
                    try:
                        if pd.isna(temp):
                            return np.nan

                        # 如果已经是数值，直接返回
                        if isinstance(temp, (int, float, np.integer, np.floating)):
                            return float(temp)

                        temp_str = str(temp)
                        # 清理字符串
                        temp_str = temp_str.replace('°C', '').replace('℃', '').replace('C', '').strip()

                        if '-' in temp_str:
                            parts = temp_str.split('-')
                            if len(parts) == 2:
                                try:
                                    low = float(parts[0].strip())
                                    high = float(parts[1].strip())
                                    return (low + high) / 2
                                except:
                                    pass

                        # 尝试直接转换为浮点数
                        return float(temp_str)
                    except:
                        return np.nan

                df['温度_数值'] = df['温度'].apply(safe_parse_temperature)
                st.markdown(f'<div class="info-box">✅ 温度处理完成，有效值数量: {df["温度_数值"].notna().sum()}</div>',
                            unsafe_allow_html=True)

            # 3. 处理盐度列
            if '盐度' in df.columns:
                st.markdown('<div class="info-box">🧂 处理盐度列...</div>', unsafe_allow_html=True)

                def safe_parse_salinity(sal):
                    try:
                        if pd.isna(sal):
                            return np.nan

                        if isinstance(sal, (int, float, np.integer, np.floating)):
                            return float(sal)

                        sal_str = str(sal)
                        sal_str = sal_str.replace('‰', '').replace('ppt', '').strip()

                        if not sal_str or sal_str.lower() in ['nan', 'na', 'n/a']:
                            return np.nan

                        return float(sal_str)
                    except:
                        return np.nan

                df['盐度_数值'] = df['盐度'].apply(safe_parse_salinity)
                st.markdown(f'<div class="info-box">✅ 盐度处理完成，有效值数量: {df["盐度_数值"].notna().sum()}</div>',
                            unsafe_allow_html=True)

            # 4. 处理目标变量
            target_vars = ['TN', 'TP', 'TSS']
            for var in target_vars:
                if var in df.columns:
                    st.markdown(f'<div class="info-box">📊 处理{var}列...</div>', unsafe_allow_html=True)

                    def safe_convert_target(value):
                        try:
                            if pd.isna(value):
                                return np.nan

                            if isinstance(value, (int, float, np.integer, np.floating)):
                                return float(value)

                            value_str = str(value)
                            # 处理特殊标记
                            if value_str.lower() in ['未测量', 'na', 'n/a', 'nan', 'null', '', '-999', '未测']:
                                return np.nan

                            return float(value_str)
                        except:
                            return np.nan

                    df[var] = df[var].apply(safe_convert_target)
                    st.markdown(f'<div class="info-box">📈 {var}有效样本: {df[var].notna().sum()}/{len(df)}</div>',
                                unsafe_allow_html=True)

            # 5. 处理缺失值
            st.markdown('<div class="info-box">🔍 处理缺失值...</div>', unsafe_allow_html=True)

            # 记录处理前的行数
            before_clean = len(df)

            # 删除目标变量完全缺失的行
            target_columns = [col for col in target_vars if col in df.columns]
            if target_columns:
                df = df.dropna(subset=target_columns, how='all')

            after_clean = len(df)
            st.markdown(f'<div class="info-box">✅ 删除目标变量完全缺失的行: {before_clean} → {after_clean} 行</div>',
                        unsafe_allow_html=True)

            # 用适当的值填充缺失的温度和盐度
            if '温度_数值' in df.columns:
                temp_missing = df['温度_数值'].isna().sum()
                if temp_missing > 0:
                    # 尝试用相同物种的平均温度填充
                    df['温度_数值'] = df.groupby(['物种', '栖息环境'])['温度_数值'].transform(
                        lambda x: x.fillna(x.mean())
                    )
                    # 如果还有缺失，用全局平均值填充
                    df['温度_数值'] = df['温度_数值'].fillna(df['温度_数值'].mean())
                    st.markdown(f'<div class="info-box">✅ 填充了 {temp_missing} 个温度缺失值</div>',
                                unsafe_allow_html=True)

            if '盐度_数值' in df.columns:
                salinity_missing = df['盐度_数值'].isna().sum()
                if salinity_missing > 0:
                    # 根据栖息环境设置默认盐度
                    df.loc[df['栖息环境'] == '淡水', '盐度_数值'] = 0
                    df.loc[df['栖息环境'] == '海水', '盐度_数值'] = df.loc[
                        df['栖息环境'] == '海水', '盐度_数值'].fillna(35)
                    # 用环境平均值填充剩余的
                    df['盐度_数值'] = df.groupby('栖息环境')['盐度_数值'].transform(
                        lambda x: x.fillna(x.mean())
                    )
                    st.markdown(f'<div class="info-box">✅ 填充了 {salinity_missing} 个盐度缺失值</div>',
                                unsafe_allow_html=True)

            # 6. 数据验证
            st.markdown('<div class="info-box">📋 数据验证结果:</div>', unsafe_allow_html=True)

            # 创建统计信息卡片
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f'<div class="metric-card">总样本数: {len(df)}</div>', unsafe_allow_html=True)

                if '物种' in df.columns:
                    st.markdown(f'<div class="metric-card">物种数量: {df["物种"].nunique()}</div>',
                                unsafe_allow_html=True)

            with col2:
                if '物种类别' in df.columns:
                    st.markdown(
                        f'<div class="metric-card">物种类别: {", ".join(df["物种类别"].unique().tolist())}</div>',
                        unsafe_allow_html=True)

                if '栖息环境' in df.columns:
                    st.markdown(
                        f'<div class="metric-card">栖息环境: {", ".join(df["栖息环境"].unique().tolist())}</div>',
                        unsafe_allow_html=True)

            with col3:
                if '时间' in df.columns:
                    st.markdown(
                        f'<div class="metric-card">时间范围: {df["时间"].min()} - {df["时间"].max()} 小时</div>',
                        unsafe_allow_html=True)

                if '温度_数值' in df.columns:
                    st.markdown(
                        f'<div class="metric-card">温度范围: {df["温度_数值"].min():.1f} - {df["温度_数值"].max():.1f} °C</div>',
                        unsafe_allow_html=True)

            # 目标变量统计
            for var in target_vars:
                if var in df.columns and df[var].notna().sum() > 0:
                    valid_count = df[var].notna().sum()
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(
                            f'<div class="metric-card">{var}有效样本: {valid_count}/{len(df)} ({valid_count / len(df) * 100:.1f}%)</div>',
                            unsafe_allow_html=True)
                    with col2:
                        st.markdown(
                            f'<div class="metric-card">{var}范围: {df[var].min():.2f} - {df[var].max():.2f} mg/L</div>',
                            unsafe_allow_html=True)

            self.processed_df = df.reset_index(drop=True)
            st.markdown(
                f'<div class="success-box">🎉 数据预处理完成！处理前: {initial_rows} 行, 处理后: {len(self.processed_df)} 行</div>',
                unsafe_allow_html=True)
            return self.processed_df

        except Exception as e:
            st.error(f"数据预处理过程中出错: {e}")
            st.code(traceback.format_exc())
            return None

    def get_data_statistics(self):
        """获取数据统计信息"""
        if self.processed_df is None or self.processed_df.empty:
            return {}

        df = self.processed_df
        stats = {
            '总样本数': len(df),
            '物种数量': df['物种'].nunique(),
        }

        if '物种类别' in df.columns:
            stats['物种类别'] = ', '.join(df['物种类别'].dropna().unique())

        if '栖息环境' in df.columns:
            stats['栖息环境'] = ', '.join(df['栖息环境'].dropna().unique())

        if '时间' in df.columns:
            stats['时间范围'] = f"{df['时间'].min()}-{df['时间'].max()}小时"

        if '温度_数值' in df.columns:
            stats['温度范围'] = f"{df['温度_数值'].min():.1f}-{df['温度_数值'].max():.1f}°C"

        if '盐度_数值' in df.columns:
            stats['盐度范围'] = f"{df['盐度_数值'].min():.1f}-{df['盐度_数值'].max():.1f}‰"

        target_vars = ['TN', 'TP', 'TSS']
        for var in target_vars:
            if var in df.columns and df[var].notna().sum() > 0:
                stats[f'{var}范围'] = f"{df[var].min():.2f}-{df[var].max():.2f} mg/L"
                stats[f'{var}平均值'] = f"{df[var].mean():.2f} mg/L"

        return stats


class AquaticPredictor:
    """水生生物环境响应预测模型"""

    def __init__(self):
        self.models = {}
        self.label_encoders = {}
        self.scalers = {}
        self.is_trained = False
        self.training_data_info = {}
        self.feature_importance = {}
        self.target_variables = ['TN', 'TP', 'TSS']

    def prepare_features(self, df):
        """准备特征数据"""
        try:
            df_features = df.copy()

            # 编码分类变量
            categorical_cols = ['栖息环境', '物种类别', '物种']
            for col in categorical_cols:
                if col in df_features.columns:
                    # 处理缺失值
                    df_features[col] = df_features[col].fillna('未知')
                    le = LabelEncoder()
                    df_features[f'{col}_编码'] = le.fit_transform(df_features[col].astype(str))
                    self.label_encoders[col] = le

            # 构建特征集 - 使用统一的命名规则
            feature_cols = []

            # 数值特征
            if '时间' in df_features.columns:
                feature_cols.append('时间')
            if '温度_数值' in df_features.columns:
                feature_cols.append('温度_数值')
            if '盐度_数值' in df_features.columns:
                feature_cols.append('盐度_数值')

            # 编码特征
            for col in categorical_cols:
                if f'{col}_编码' in df_features.columns:
                    feature_cols.append(f'{col}_编码')

            # 目标变量
            target_vars = []
            for var in self.target_variables:
                if var in df_features.columns:
                    target_vars.append(var)

            if not target_vars:
                st.error("没有找到目标变量(TN/TP/TSS)")
                return None, None, None, None

            # 只保留特征列和目标列都存在的列
            available_features = [col for col in feature_cols if col in df_features.columns]
            X = df_features[available_features]
            y = df_features[target_vars]

            # 只保留目标变量完整的样本
            complete_mask = y.notna().all(axis=1)
            X = X[complete_mask]
            y = y[complete_mask]

            # 使用卡片显示特征信息
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f'<div class="metric-card">有效样本数量: {len(X)}</div>', unsafe_allow_html=True)
            with col2:
                st.markdown(f'<div class="metric-card">特征维度: {X.shape[1]}</div>', unsafe_allow_html=True)
            with col3:
                st.markdown(f'<div class="metric-card">目标变量: {len(target_vars)}个</div>', unsafe_allow_html=True)

            st.markdown(f'<div class="info-box">📋 特征列表: {available_features}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-box">🎯 目标变量: {target_vars}</div>', unsafe_allow_html=True)

            return X, y, available_features, target_vars

        except Exception as e:
            st.error(f"准备特征时出错: {e}")
            st.code(traceback.format_exc())
            return None, None, None, None

    def train_models(self, X, y, feature_cols, target_vars):
        """训练预测模型"""
        try:
            # 创建进度指示器
            progress_bar = st.progress(0)
            status_text = st.empty()

            # 添加模型训练标题
            st.markdown('<div class="sub-header">模型训练进度</div>', unsafe_allow_html=True)

            # 定义模型
            models = {
                '随机森林': Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', RandomForestRegressor(random_state=42, n_jobs=-1))
                ]),
                '梯度提升': Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', GradientBoostingRegressor(random_state=42))
                ]),
                '岭回归': Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', Ridge())
                ])
            }

            # 超参数网格
            param_grids = {
                '随机森林': {
                    'model__n_estimators': [50, 100],
                    'model__max_depth': [5, 10, None],
                    'model__min_samples_split': [2, 5]
                },
                '梯度提升': {
                    'model__n_estimators': [50, 100],
                    'model__learning_rate': [0.1, 0.05],
                    'model__max_depth': [3, 5]
                },
                '岭回归': {
                    'model__alpha': [0.1, 1.0, 10.0]
                }
            }

            # 检查数据量是否足够
            if len(X) < 20:
                st.markdown(f'<div class="warning-box">⚠️ 样本量较少 ({len(X)} 个)，可能影响模型训练效果</div>',
                            unsafe_allow_html=True)

            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # 训练每个模型
            self.models = {}
            best_model_name = None
            best_score = -np.inf

            model_count = len(models)
            for i, (name, model) in enumerate(models.items()):
                status_text.markdown(f'<div class="info-box">🤖 训练 {name} 模型... ({i + 1}/{model_count})</div>',
                                     unsafe_allow_html=True)

                try:
                    # 使用多输出回归
                    multi_model = MultiOutputRegressor(model)

                    # 网格搜索
                    grid_search = GridSearchCV(
                        multi_model,
                        {f'estimator__{k}': v for k, v in param_grids[name].items()},
                        cv=min(5, len(X_train)),  # 确保交叉验证折数不超过样本数
                        scoring='r2',
                        n_jobs=-1,
                        verbose=0
                    )

                    grid_search.fit(X_train, y_train)

                    # 评估
                    y_pred = grid_search.predict(X_test)

                    # 计算每个目标的R²分数
                    r2_scores = []
                    for j, target in enumerate(target_vars):
                        if len(y_test) > 0:
                            score = r2_score(y_test.iloc[:, j], y_pred[:, j])
                            r2_scores.append(score)
                        else:
                            r2_scores.append(0)

                    avg_r2 = np.mean(r2_scores) if r2_scores else 0

                    self.models[name] = {
                        'pipeline': grid_search.best_estimator_,
                        'best_params': grid_search.best_params_,
                        'test_r2_scores': dict(zip(target_vars, r2_scores)),
                        'avg_r2': avg_r2,
                        'predictions': y_pred
                    }

                    if avg_r2 > best_score:
                        best_score = avg_r2
                        best_model_name = name

                except Exception as e:
                    st.error(f"{name} 模型训练失败: {e}")

                progress_bar.progress((i + 1) / model_count)

            if best_model_name:
                self.models['best_model'] = best_model_name
                self.models['X_test'] = X_test
                self.models['y_test'] = y_test
                self.models['feature_names'] = feature_cols
                self.models['target_names'] = target_vars

                # 计算特征重要性
                if best_model_name == '随机森林':
                    self.calculate_feature_importance(X_test, y_test)

            self.is_trained = True
            self.training_data_info = {
                'feature_names': feature_cols,
                'target_names': target_vars,
                'num_samples': len(X)
            }

            status_text.markdown('<div class="success-box">✅ 模型训练完成!</div>', unsafe_allow_html=True)
            progress_bar.progress(1.0)

            return best_model_name, best_score

        except Exception as e:
            st.error(f"模型训练过程中出错: {e}")
            st.code(traceback.format_exc())
            return None, None

    def calculate_feature_importance(self, X, y):
        """计算特征重要性"""
        try:
            if '随机森林' in self.models:
                model = self.models['随机森林']['pipeline']

                # 获取特征重要性
                importances = []
                for i, estimator in enumerate(model.estimators_):
                    importances.append(estimator.named_steps['model'].feature_importances_)

                avg_importance = np.mean(importances, axis=0)

                self.feature_importance = {
                    'features': self.models['feature_names'],
                    'importance': avg_importance.tolist()
                }
        except Exception as e:
            st.warning(f"计算特征重要性时出错: {e}")

    def predict(self, input_dict):
        """预测"""
        if not self.is_trained:
            st.error("模型未训练，无法进行预测")
            return None

        try:
            # 获取训练时的特征列表
            feature_names = self.models.get('feature_names', [])
            if not feature_names:
                st.error("无法获取训练时的特征列表")
                return None

            # 准备特征向量，严格按照训练时的特征顺序
            features = []

            for feature_name in feature_names:
                if feature_name == '时间':
                    features.append(input_dict.get('时间', 0))
                elif feature_name == '温度_数值':
                    features.append(input_dict.get('温度', 25))
                elif feature_name == '盐度_数值':
                    features.append(input_dict.get('盐度', 0))
                elif feature_name == '栖息环境_编码':
                    le = self.label_encoders.get('栖息环境')
                    value = input_dict.get('栖息环境', '未知')
                    if le:
                        try:
                            encoded = le.transform([value])[0]
                        except:
                            encoded = 0
                    else:
                        encoded = 0
                    features.append(encoded)
                elif feature_name == '物种类别_编码':
                    le = self.label_encoders.get('物种类别')
                    value = input_dict.get('物种类别', '未知')
                    if le:
                        try:
                            encoded = le.transform([value])[0]
                        except:
                            encoded = 0
                    else:
                        encoded = 0
                    features.append(encoded)
                elif feature_name == '物种_编码':
                    le = self.label_encoders.get('物种')
                    value = input_dict.get('物种', '未知')
                    if le:
                        try:
                            encoded = le.transform([value])[0]
                        except:
                            encoded = 0
                    else:
                        encoded = 0
                    features.append(encoded)
                else:
                    # 对于未知特征，使用默认值0
                    features.append(0)

            features = np.array([features])

            # 验证特征数量
            expected_features = len(feature_names)
            actual_features = len(features[0])

            if actual_features != expected_features:
                st.error(f"特征数量不匹配: 预期{expected_features}个，实际{actual_features}个")
                st.info(f"特征列表: {feature_names}")
                return None

            # 使用最佳模型预测
            best_model_name = self.models.get('best_model')
            if best_model_name and best_model_name in self.models:
                pipeline = self.models[best_model_name]['pipeline']
                prediction = pipeline.predict(features)[0]

                # 创建结果字典
                result = {}
                target_names = self.models.get('target_names', [])
                for i, target in enumerate(target_names):
                    result[target] = prediction[i] if i < len(prediction) else np.nan

                return result
            else:
                st.error("没有找到最佳模型")
                return None

        except Exception as e:
            st.error(f"预测失败: {e}")
            st.info(f"特征列表: {self.models.get('feature_names', [])}")
            st.info(f"输入数据: {input_dict}")
            return None

    def save_model(self, filepath):
        """保存模型"""
        if not self.is_trained:
            st.error("模型尚未训练，无法保存")
            return False

        try:
            model_data = {
                'models': self.models,
                'label_encoders': self.label_encoders,
                'feature_importance': self.feature_importance,
                'is_trained': self.is_trained,
                'training_data_info': self.training_data_info
            }

            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)

            st.success(f"模型已保存到: {filepath}")
            return True
        except Exception as e:
            st.error(f"保存模型失败: {e}")
            return False

    def load_model(self, filepath):
        """加载模型"""
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)

            self.models = model_data['models']
            self.label_encoders = model_data['label_encoders']
            self.feature_importance = model_data.get('feature_importance', {})
            self.is_trained = model_data['is_trained']
            self.training_data_info = model_data.get('training_data_info', {})

            st.success(f"模型已从 {filepath} 加载")
            return True
        except Exception as e:
            st.error(f"加载模型失败: {e}")
            return False


class SpeciesOptimizer:
    """物种优化器"""

    def __init__(self, predictor, data):
        self.predictor = predictor
        self.data = data

    def find_optimal_species(self, conditions, target_time=72, target_variables=['TN', 'TP']):
        """寻找最优物种"""
        try:
            results = []

            # 获取候选物种
            if '栖息环境' in conditions:
                env = conditions['栖息环境']
                candidate_species = self.data[self.data['栖息环境'] == env]['物种'].unique()
            else:
                candidate_species = self.data['物种'].unique()

            # 初始水质值
            initial_data = self.data[self.data['时间'] == 0]

            for species in candidate_species:
                # 获取物种类别
                species_data = self.data[self.data['物种'] == species]
                if species_data.empty:
                    continue

                category = species_data['物种类别'].iloc[0] if '物种类别' in species_data.columns else '未知'

                # 预测
                prediction_input = {
                    '时间': target_time,
                    '温度': conditions.get('温度', 25),
                    '盐度': conditions.get('盐度', 0),
                    '栖息环境': conditions.get('栖息环境', '海水'),
                    '物种类别': category,
                    '物种': species
                }

                prediction = self.predictor.predict(prediction_input)

                if prediction is None:
                    continue

                # 计算去除率
                removal_rates = {}
                for var in target_variables:
                    if var in prediction and var in initial_data.columns:
                        # 获取该物种的初始值
                        species_initial_data = initial_data[initial_data['物种'] == species]
                        if len(species_initial_data) > 0 and var in species_initial_data.columns:
                            initial_val = species_initial_data[var].mean()
                            if initial_val > 0:
                                removal = ((initial_val - prediction[var]) / initial_val) * 100
                                removal_rates[f'{var}_去除率%'] = max(0, removal)
                            else:
                                removal_rates[f'{var}_去除率%'] = 0

                # 计算综合评分
                if removal_rates:
                    avg_removal = np.mean(list(removal_rates.values()))
                else:
                    avg_removal = 0

                result = {
                    '物种': species,
                    '时间': target_time,
                    '温度': conditions.get('温度', 25),
                    '栖息环境': conditions.get('栖息环境', '海水'),
                    '综合评分': avg_removal
                }

                # 添加预测值和去除率
                for var in target_variables:
                    if var in prediction:
                        result[f'预测{var}'] = prediction[var]
                    if f'{var}_去除率%' in removal_rates:
                        result[f'{var}_去除率%'] = removal_rates[f'{var}_去除率%']

                results.append(result)

            if results:
                return pd.DataFrame(results).sort_values('综合评分', ascending=False)
            else:
                return pd.DataFrame()

        except Exception as e:
            st.error(f"优化分析时出错: {e}")
            return pd.DataFrame()


# 初始化session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'processed_df' not in st.session_state:
    st.session_state.processed_df = None
if 'sheet_names' not in st.session_state:
    st.session_state.sheet_names = []
if 'original_sheets' not in st.session_state:
    st.session_state.original_sheets = {}
if 'optimal_results' not in st.session_state:
    st.session_state.optimal_results = None


# 页面函数
def show_data_exploration():
    st.markdown('<div class="main-header">📊 数据加载与探索</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-header">数据上传</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "上传Excel文件（支持多工作表）或CSV文件",
            type=['xlsx', 'xls', 'csv'],
            key="data_upload"
        )

        if uploaded_file is not None:
            try:
                processor = AquaticDataProcessor()
                df, sheet_names = processor.load_excel_with_sheets(uploaded_file)

                if df is not None and len(df) > 0:
                    st.session_state.processor = processor
                    st.session_state.sheet_names = sheet_names
                    st.session_state.original_sheets = processor.original_sheets

                    # 显示工作表信息
                    if len(sheet_names) > 1:
                        st.markdown(
                            f'<div class="info-box">📋 检测到 {len(sheet_names)} 个工作表: {", ".join(sheet_names)}</div>',
                            unsafe_allow_html=True)

                    # 预处理数据
                    with st.spinner("正在预处理数据..."):
                        processed_df = processor.preprocess_data()

                    if processed_df is not None:
                        st.session_state.processed_df = processed_df

                        # 显示数据统计
                        stats = processor.get_data_statistics()

                        st.markdown('<div class="section-header">数据统计信息</div>', unsafe_allow_html=True)

                        # 使用卡片布局显示统计信息
                        col_stat1, col_stat2, col_stat3 = st.columns(3)

                        with col_stat1:
                            for key, value in list(stats.items())[:3]:
                                st.markdown(f'<div class="metric-card">{key}: {value}</div>', unsafe_allow_html=True)

                        with col_stat2:
                            for key, value in list(stats.items())[3:6]:
                                st.markdown(f'<div class="metric-card">{key}: {value}</div>', unsafe_allow_html=True)

                        with col_stat3:
                            for key, value in list(stats.items())[6:]:
                                st.markdown(f'<div class="metric-card">{key}: {value}</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"数据处理失败: {e}")
                st.code(traceback.format_exc())

    with col2:
        if st.session_state.processed_df is not None:
            st.markdown('<div class="section-header">数据预览</div>', unsafe_allow_html=True)

            tab1, tab2, tab3 = st.tabs(["📋 完整数据", "📄 各工作表数据", "📈 数据摘要"])

            with tab1:
                st.dataframe(st.session_state.processed_df.head(20), use_container_width=True)

            with tab2:
                selected_sheet = st.selectbox(
                    "选择工作表查看",
                    st.session_state.sheet_names
                )
                if selected_sheet in st.session_state.original_sheets:
                    st.dataframe(
                        st.session_state.original_sheets[selected_sheet].head(20),
                        use_container_width=True
                    )

            with tab3:
                st.markdown('<div class="sub-header">数据摘要统计</div>', unsafe_allow_html=True)
                st.dataframe(st.session_state.processed_df.describe(), use_container_width=True)


def show_data_visualization():
    st.markdown('<div class="main-header">📈 数据可视化分析</div>', unsafe_allow_html=True)

    if st.session_state.processed_df is None:
        st.markdown('<div class="warning-box">⚠️ 请先上传并预处理数据</div>', unsafe_allow_html=True)
        return

    df = st.session_state.processed_df

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-header">数据分布分析</div>', unsafe_allow_html=True)

        viz_type = st.selectbox(
            "选择可视化类型",
            ["水质指标分布", "物种对比", "时间趋势", "环境对比", "淡水海水TSS对比"]
        )

        if viz_type == "水质指标分布":
            target_vars = [col for col in ['TN', 'TP', 'TSS'] if col in df.columns]

            if target_vars:
                fig, axes = plt.subplots(len(target_vars), 1, figsize=(10, 4 * len(target_vars)))
                if len(target_vars) == 1:
                    axes = [axes]

                colors = ['skyblue', 'lightcoral', 'lightgreen']
                for i, var in enumerate(target_vars):
                    axes[i].hist(df[var].dropna(), bins=30, alpha=0.7,
                                 color=colors[i % len(colors)], edgecolor='black')
                    # 设置标题和标签字体
                    axes[i].set_title(f'{var}值分布', fontproperties={'family': 'SimSun', 'size': 14})
                    axes[i].set_xlabel(f'{var}值 (mg/L)', fontproperties={'family': 'SimSun', 'size': 12})
                    axes[i].set_ylabel('频数', fontproperties={'family': 'SimSun', 'size': 12})
                    axes[i].grid(True, alpha=0.3)

                    # 设置刻度标签字体
                    for label in axes[i].get_xticklabels():
                        label.set_fontproperties('Times New Roman')
                    for label in axes[i].get_yticklabels():
                        label.set_fontproperties('Times New Roman')

                plt.tight_layout()
                st.pyplot(fig)

        elif viz_type == "物种对比":
            species_list = df['物种'].unique()[:10]  # 显示前10个物种

            target_var = st.selectbox(
                "选择水质指标",
                [col for col in ['TN', 'TP', 'TSS'] if col in df.columns]
            )

            if target_var in df.columns:
                species_avg = df.groupby('物种')[target_var].mean().sort_values()

                fig, ax = plt.subplots(figsize=(10, 6))
                species_avg.tail(10).plot(kind='barh', color='lightblue', ax=ax)
                ax.set_xlabel(f'平均{target_var}值 (mg/L)', fontproperties={'family': 'SimSun', 'size': 12})
                ax.set_title('物种水质指标对比', fontproperties={'family': 'SimSun', 'size': 14})
                ax.grid(True, alpha=0.3)

                # 设置刻度标签字体
                for label in ax.get_xticklabels():
                    label.set_fontproperties('SimSun')
                for label in ax.get_yticklabels():
                    label.set_fontproperties('SimSun')

                plt.tight_layout()
                st.pyplot(fig)

    with col2:
        st.markdown('<div class="section-header">趋势分析</div>', unsafe_allow_html=True)

        if '时间' in df.columns:
            time_points = sorted(df['时间'].unique())

            # 选择物种和环境
            species_options = df['物种'].unique()
            env_options = df['栖息环境'].unique()

            selected_species = st.multiselect(
                "选择物种",
                species_options,
                default=species_options[:3] if len(species_options) > 3 else species_options
            )

            selected_env = st.selectbox("选择环境", env_options)

            # 选择图表类型
            chart_type = st.radio(
                "选择图表类型",
                ["柱状图", "折线图"],
                key="chart_type"
            )

            if selected_species:
                # 根据选择的图表类型决定子图数量
                if chart_type == "柱状图":
                    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
                else:
                    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

                # 筛选数据
                plot_data = df[(df['物种'].isin(selected_species)) &
                               (df['栖息环境'] == selected_env)]

                if not plot_data.empty:
                    # 获取时间点
                    time_points = sorted(plot_data['时间'].unique())

                    # 定义颜色
                    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

                    # TN趋势
                    if chart_type == "柱状图":
                        # 柱状图显示
                        bar_width = 0.8 / len(selected_species)
                        for i, species in enumerate(selected_species):
                            species_data = plot_data[plot_data['物种'] == species]
                            if not species_data.empty and 'TN' in species_data.columns:
                                # 按时间分组求平均值
                                time_avg = species_data.groupby('时间')['TN'].mean()
                                positions = np.arange(len(time_points)) + i * bar_width
                                axes[0].bar(positions, [time_avg.get(t, 0) for t in time_points],
                                            width=bar_width, label=species, color=colors[i % len(colors)], alpha=0.8)

                        axes[0].set_title(f'{selected_env}环境TN值变化趋势',
                                          fontproperties={'family': 'SimSun', 'size': 14})
                        axes[0].set_xlabel('时间 (h)', fontproperties={'family': 'SimSun', 'size': 12})
                        axes[0].set_ylabel('TN值 (mg/L)', fontproperties={'family': 'SimSun', 'size': 12})
                        axes[0].set_xticks(np.arange(len(time_points)) + bar_width * (len(selected_species) - 1) / 2)
                        axes[0].set_xticklabels(time_points)
                        axes[0].legend(prop={'family': 'SimSun', 'size': 10})
                        axes[0].grid(True, alpha=0.3)

                        # TP趋势
                        for i, species in enumerate(selected_species):
                            species_data = plot_data[plot_data['物种'] == species]
                            if not species_data.empty and 'TP' in species_data.columns:
                                time_avg = species_data.groupby('时间')['TP'].mean()
                                positions = np.arange(len(time_points)) + i * bar_width
                                axes[1].bar(positions, [time_avg.get(t, 0) for t in time_points],
                                            width=bar_width, label=species, color=colors[i % len(colors)], alpha=0.8)

                        axes[1].set_title(f'{selected_env}环境TP值变化趋势',
                                          fontproperties={'family': 'SimSun', 'size': 14})
                        axes[1].set_xlabel('时间 (h)', fontproperties={'family': 'SimSun', 'size': 12})
                        axes[1].set_ylabel('TP值 (mg/L)', fontproperties={'family': 'SimSun', 'size': 12})
                        axes[1].set_xticks(np.arange(len(time_points)) + bar_width * (len(selected_species) - 1) / 2)
                        axes[1].set_xticklabels(time_points)
                        axes[1].legend(prop={'family': 'SimSun', 'size': 10})
                        axes[1].grid(True, alpha=0.3)

                        # TSS趋势
                        for i, species in enumerate(selected_species):
                            species_data = plot_data[plot_data['物种'] == species]
                            if not species_data.empty and 'TSS' in species_data.columns:
                                time_avg = species_data.groupby('时间')['TSS'].mean()
                                positions = np.arange(len(time_points)) + i * bar_width
                                axes[2].bar(positions, [time_avg.get(t, 0) for t in time_points],
                                            width=bar_width, label=species, color=colors[i % len(colors)], alpha=0.8)

                        axes[2].set_title(f'{selected_env}环境TSS值变化趋势',
                                          fontproperties={'family': 'SimSun', 'size': 14})
                        axes[2].set_xlabel('时间 (h)', fontproperties={'family': 'SimSun', 'size': 12})
                        axes[2].set_ylabel('TSS值 (mg/L)', fontproperties={'family': 'SimSun', 'size': 12})
                        axes[2].set_xticks(np.arange(len(time_points)) + bar_width * (len(selected_species) - 1) / 2)
                        axes[2].set_xticklabels(time_points)
                        axes[2].legend(prop={'family': 'SimSun', 'size': 10})
                        axes[2].grid(True, alpha=0.3)

                    else:
                        # 原有的折线图显示
                        for species in selected_species:
                            species_data = plot_data[plot_data['物种'] == species]
                            if not species_data.empty and 'TN' in species_data.columns:
                                axes[0].plot(species_data['时间'], species_data['TN'],
                                             label=species, marker='o', linewidth=2)

                        axes[0].set_title(f'{selected_env}环境TN值变化趋势',
                                          fontproperties={'family': 'SimSun', 'size': 14})
                        axes[0].set_xlabel('时间 (h)', fontproperties={'family': 'Times New Roman', 'size': 12})
                        axes[0].set_ylabel('TN值 (mg/L)', fontproperties={'family': 'Times New Roman', 'size': 12})
                        axes[0].legend(prop={'family': 'SimSun', 'size': 10})
                        axes[0].grid(True, alpha=0.3)

                        for species in selected_species:
                            species_data = plot_data[plot_data['物种'] == species]
                            if not species_data.empty and 'TP' in species_data.columns:
                                axes[1].plot(species_data['时间'], species_data['TP'],
                                             label=species, marker='s', linewidth=2)

                        axes[1].set_title(f'{selected_env}环境TP值变化趋势',
                                          fontproperties={'family': 'SimSun', 'size': 14})
                        axes[1].set_xlabel('时间 (h)', fontproperties={'family': 'Times New Roman', 'size': 12})
                        axes[1].set_ylabel('TP值 (mg/L)', fontproperties={'family': 'Times New Roman', 'size': 12})
                        axes[1].legend(prop={'family': 'SimSun', 'size': 10})
                        axes[1].grid(True, alpha=0.3)

                    # 设置刻度标签字体
                    for ax in axes:
                        for label in ax.get_xticklabels():
                            label.set_fontproperties('Times New Roman')
                        for label in ax.get_yticklabels():
                            label.set_fontproperties('Times New Roman')

                plt.tight_layout()
                st.pyplot(fig)


def show_model_training():
    st.markdown('<div class="main-header">🤖 模型训练与评估</div>', unsafe_allow_html=True)

    if st.session_state.processed_df is None:
        st.markdown('<div class="warning-box">⚠️ 请先上传并预处理数据</div>', unsafe_allow_html=True)
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-header">模型训练设置</div>', unsafe_allow_html=True)

        # 选择目标变量
        available_targets = [col for col in ['TN', 'TP', 'TSS']
                             if col in st.session_state.processed_df.columns]

        selected_targets = st.multiselect(
            "选择预测目标",
            available_targets,
            default=available_targets
        )

        if not selected_targets:
            st.markdown('<div class="warning-box">⚠️ 请至少选择一个预测目标</div>', unsafe_allow_html=True)
            return

        if st.button("开始训练模型", type="primary", use_container_width=True):
            with st.spinner("正在训练模型，请稍候..."):
                predictor = AquaticPredictor()
                predictor.target_variables = selected_targets

                # 准备特征
                X, y, feature_cols, target_vars = predictor.prepare_features(
                    st.session_state.processed_df
                )

                if X is not None and y is not None:
                    # 训练模型
                    best_model, best_score = predictor.train_models(
                        X, y, feature_cols, target_vars
                    )

                    st.session_state.predictor = predictor

                    if best_model:
                        st.markdown(
                            f'<div class="success-box">✅ 模型训练完成！最佳模型: {best_model}, 平均R²: {best_score:.4f}</div>',
                            unsafe_allow_html=True)
                    else:
                        st.error("模型训练失败，请检查数据")

    with col2:
        if st.session_state.predictor is not None and st.session_state.predictor.is_trained:
            st.markdown('<div class="section-header">模型评估结果</div>', unsafe_allow_html=True)

            predictor = st.session_state.predictor

            # 显示最佳模型信息
            if 'best_model' in predictor.models:
                best_model_name = predictor.models['best_model']
                best_model_info = predictor.models[best_model_name]

                col_model1, col_model2 = st.columns(2)
                with col_model1:
                    st.markdown(f'<div class="metric-card">最佳模型: {best_model_name}</div>', unsafe_allow_html=True)
                with col_model2:
                    st.markdown(f'<div class="metric-card">平均R²分数: {best_model_info["avg_r2"]:.4f}</div>',
                                unsafe_allow_html=True)

                # 各目标变量的R²分数
                st.markdown('<div class="sub-header">各目标变量R²分数</div>', unsafe_allow_html=True)
                for target, score in best_model_info['test_r2_scores'].items():
                    col_score1, col_score2 = st.columns([1, 3])
                    with col_score1:
                        st.markdown(f'**{target}:**')
                    with col_score2:
                        # 创建进度条显示R²分数
                        progress_value = max(0, min(1.0, score))
                        st.progress(progress_value, text=f'{score:.4f}')

                # 特征重要性
                if predictor.feature_importance:
                    st.markdown('<div class="sub-header">特征重要性</div>', unsafe_allow_html=True)

                    importance_df = pd.DataFrame({
                        '特征': predictor.feature_importance['features'],
                        '重要性': predictor.feature_importance['importance']
                    }).sort_values('重要性', ascending=False)

                    fig, ax = plt.subplots(figsize=(10, 6))
                    y_pos = np.arange(len(importance_df))
                    ax.barh(y_pos, importance_df['重要性'])
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(importance_df['特征'])
                    ax.set_xlabel('重要性', fontproperties={'family': 'SimSun', 'size': 12})
                    ax.set_title('特征重要性排序', fontproperties={'family': 'SimSun', 'size': 14})
                    ax.grid(True, alpha=0.3)

                    # 设置刻度标签字体
                    for label in ax.get_xticklabels():
                        label.set_fontproperties('SimSun')
                    for label in ax.get_yticklabels():
                        label.set_fontproperties('SimSun')

                    plt.tight_layout()
                    st.pyplot(fig)

        # 模型管理
        st.markdown('<div class="section-header">模型管理</div>', unsafe_allow_html=True)

        col_save, col_load = st.columns(2)

        with col_save:
            if st.session_state.predictor is not None and st.session_state.predictor.is_trained:
                if st.button("💾 保存模型", use_container_width=True):
                    model_path = "aquatic_predictor.pkl"
                    if st.session_state.predictor.save_model(model_path):
                        st.success(f"模型已保存为 {model_path}")

        with col_load:
            uploaded_model = st.file_uploader(
                "上传已有模型文件",
                type=['pkl'],
                key="model_upload"
            )

            if uploaded_model is not None:
                try:
                    with open("temp_model.pkl", "wb") as f:
                        f.write(uploaded_model.getbuffer())

                    predictor = AquaticPredictor()
                    if predictor.load_model("temp_model.pkl"):
                        st.session_state.predictor = predictor
                        st.markdown('<div class="success-box">✅ 模型加载成功!</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"模型加载失败: {e}")


def show_prediction():
    st.markdown('<div class="main-header">🔮 预测分析</div>', unsafe_allow_html=True)

    if st.session_state.predictor is None or not st.session_state.predictor.is_trained:
        st.markdown('<div class="warning-box">⚠️ 请先训练或加载模型</div>', unsafe_allow_html=True)
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-header">预测参数设置</div>', unsafe_allow_html=True)

        predictor = st.session_state.predictor

        # 获取可用的选项
        if st.session_state.processed_df is not None:
            df = st.session_state.processed_df

            environments = df['栖息环境'].unique()
            categories = df['物种类别'].unique()

            # 物种列表（按类别筛选）
            selected_category = st.selectbox("物种类别", categories)
            species_in_category = df[df['物种类别'] == selected_category]['物种'].unique()

            # 输入参数
            time = st.slider("时间 (小时)", 0, 168, 72, 1)
            temperature = st.slider("温度 (°C)", 0.0, 40.0, 25.0, 0.5)

            # 检查是否需要盐度
            has_salinity = '盐度_数值' in df.columns
            if has_salinity:
                salinity = st.slider("盐度 (‰)", 0.0, 40.0, 25.0, 0.5)
            else:
                salinity = 0

            environment = st.selectbox("栖息环境", environments)
            species = st.selectbox("物种", species_in_category)

            # 显示特征信息用于调试
            with st.expander("🔧 显示特征信息"):
                if predictor.models and 'feature_names' in predictor.models:
                    st.info(f"模型特征列表: {predictor.models['feature_names']}")

        if st.button("🔮 进行预测", type="primary", use_container_width=True):
            with st.spinner("正在预测..."):
                input_data = {
                    '时间': time,
                    '温度': temperature,
                    '盐度': salinity,
                    '栖息环境': environment,
                    '物种类别': selected_category,
                    '物种': species
                }

                prediction = predictor.predict(input_data)

                if prediction is not None:
                    st.markdown('<div class="success-box">✅ 预测完成!</div>', unsafe_allow_html=True)

                    # 显示结果
                    st.markdown('<div class="section-header">预测结果</div>', unsafe_allow_html=True)

                    # 使用卡片布局显示预测结果
                    cols = st.columns(len(prediction))
                    for idx, (target, value) in enumerate(prediction.items()):
                        with cols[idx % len(cols)]:
                            st.metric(
                                label=f"预测{target}值",
                                value=f"{value:.3f} mg/L",
                                delta=f"目标: {target}"
                            )

                    # 计算去除率
                    if st.session_state.processed_df is not None:
                        df = st.session_state.processed_df
                        initial_data = df[df['时间'] == 0]

                        removal_rates = {}
                        for target, pred_value in prediction.items():
                            if target in initial_data.columns:
                                species_initial = initial_data[initial_data['物种'] == species]
                                if len(species_initial) > 0:
                                    initial_val = species_initial[target].mean()
                                    if initial_val > 0:
                                        removal = ((initial_val - pred_value) / initial_val) * 100
                                        removal_rates[f'{target}_去除率%'] = max(0, removal)
                                    else:
                                        removal_rates[f'{target}_去除率%'] = 0

                        if removal_rates:
                            st.markdown('<div class="sub-header">去除率分析</div>', unsafe_allow_html=True)
                            removal_cols = st.columns(len(removal_rates))
                            for idx, (label, rate) in enumerate(removal_rates.items()):
                                with removal_cols[idx % len(removal_cols)]:
                                    st.metric(
                                        label=label.replace('_去除率%', '去除率'),
                                        value=f"{rate:.2f}%",
                                        delta="净化效果"
                                    )

    with col2:
        st.markdown('<div class="section-header">批量预测</div>', unsafe_allow_html=True)

        st.markdown('<div class="info-box">📁 上传CSV文件进行批量预测</div>', unsafe_allow_html=True)

        batch_file = st.file_uploader(
            "上传批量预测文件 (CSV格式)",
            type=['csv'],
            key="batch_prediction"
        )

        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                st.markdown('<div class="info-box">📋 批量预测数据预览:</div>', unsafe_allow_html=True)
                st.dataframe(batch_df.head())

                # 检查必要的列
                required_cols = ['时间', '温度', '栖息环境', '物种类别', '物种']
                missing_cols = [col for col in required_cols if col not in batch_df.columns]

                if missing_cols:
                    st.error(f"批量预测文件缺少必要的列: {missing_cols}")
                else:
                    if st.button("🚀 执行批量预测", use_container_width=True):
                        results = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        total_rows = len(batch_df)
                        for idx, row in batch_df.iterrows():
                            input_data = {
                                '时间': row['时间'],
                                '温度': row['温度'],
                                '盐度': row.get('盐度', 0),
                                '栖息环境': row['栖息环境'],
                                '物种类别': row['物种类别'],
                                '物种': row['物种']
                            }

                            prediction = predictor.predict(input_data)

                            if prediction is not None:
                                result = {
                                    '时间': row['时间'],
                                    '温度': row['温度'],
                                    '盐度': row.get('盐度', 0),
                                    '栖息环境': row['栖息环境'],
                                    '物种类别': row['物种类别'],
                                    '物种': row['物种']
                                }

                                # 添加预测值
                                for target, value in prediction.items():
                                    result[f'预测{target}'] = value

                                # 计算去除率
                                if st.session_state.processed_df is not None:
                                    df = st.session_state.processed_df
                                    initial_data = df[df['时间'] == 0]

                                    for target in prediction.keys():
                                        if target in initial_data.columns:
                                            species_initial = initial_data[initial_data['物种'] == row['物种']]
                                            if len(species_initial) > 0:
                                                initial_val = species_initial[target].mean()
                                                if initial_val > 0:
                                                    removal = ((initial_val - prediction[target]) / initial_val) * 100
                                                    result[f'{target}_去除率%'] = max(0, removal)

                                results.append(result)

                            # 更新进度
                            progress = (idx + 1) / total_rows
                            progress_bar.progress(progress)
                            status_text.text(f"处理进度: {idx + 1}/{total_rows}")

                        if results:
                            results_df = pd.DataFrame(results)
                            st.markdown(f'<div class="success-box">✅ 批量预测完成！共预测 {len(results)} 条数据</div>',
                                        unsafe_allow_html=True)

                            # 显示结果
                            st.dataframe(results_df, use_container_width=True)

                            # 下载结果
                            csv = results_df.to_csv(index=False, encoding='utf-8-sig')
                            st.download_button(
                                label="📥 下载预测结果",
                                data=csv,
                                file_name="batch_prediction_results.csv",
                                mime="text/csv"
                            )

                        progress_bar.empty()
                        status_text.empty()
            except Exception as e:
                st.error(f"批量预测失败: {e}")


def show_optimization():
    st.markdown('<div class="main-header">⚡ 优化分析</div>', unsafe_allow_html=True)

    if st.session_state.predictor is None or not st.session_state.predictor.is_trained:
        st.markdown('<div class="warning-box">⚠️ 请先训练或加载模型</div>', unsafe_allow_html=True)
        return

    if st.session_state.processed_df is None:
        st.markdown('<div class="warning-box">⚠️ 请先加载数据</div>', unsafe_allow_html=True)
        return

    st.markdown('<div class="section-header">最优物种推荐</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        # 优化参数设置
        df = st.session_state.processed_df

        environment = st.selectbox(
            "选择环境",
            df['栖息环境'].unique(),
            key="opt_env"
        )

        target_time = st.slider(
            "目标时间 (小时)",
            0, 168, 72, 1,
            key="opt_time"
        )

        # 温度设置
        temp_option = st.radio(
            "温度设置",
            ["自动选择最佳温度", "指定温度"],
            key="temp_opt"
        )

        if temp_option == "指定温度":
            target_temp = st.slider("目标温度 (°C)", 0.0, 40.0, 25.0, 0.5)
        else:
            target_temp = None

        # 盐度设置
        if '盐度_数值' in df.columns:
            salinity_option = st.radio(
                "盐度设置",
                ["自动选择最佳盐度", "指定盐度"],
                key="sal_opt"
            )

            if salinity_option == "指定盐度":
                target_salinity = st.slider("目标盐度 (‰)", 0.0, 40.0, 25.0, 0.5)
            else:
                target_salinity = None
        else:
            target_salinity = 0

        # 选择目标变量
        available_targets = [col for col in ['TN', 'TP', 'TSS']
                             if col in df.columns]

        selected_targets = st.multiselect(
            "优化目标",
            available_targets,
            default=available_targets[:2] if len(available_targets) >= 2 else available_targets
        )

        if st.button("🔍 寻找最优配置", type="primary", use_container_width=True):
            with st.spinner("正在分析最优配置..."):
                conditions = {
                    '栖息环境': environment,
                    '温度': target_temp if target_temp is not None else 25,
                    '盐度': target_salinity if target_salinity is not None else 0
                }

                optimizer = SpeciesOptimizer(st.session_state.predictor, df)
                optimal_results = optimizer.find_optimal_species(
                    conditions, target_time, selected_targets
                )

                if not optimal_results.empty:
                    st.session_state.optimal_results = optimal_results
                    st.markdown(f'<div class="success-box">✅ 找到 {len(optimal_results)} 个物种配置</div>',
                                unsafe_allow_html=True)
                else:
                    st.error("无法找到最优配置")

    with col2:
        if st.session_state.optimal_results is not None and not st.session_state.optimal_results.empty:
            st.markdown('<div class="section-header">最优配置结果</div>', unsafe_allow_html=True)

            optimal_df = st.session_state.optimal_results

            # 显示前10个最优结果
            display_cols = ['物种', '综合评分']
            for col in optimal_df.columns:
                if '去除率%' in col or '预测' in col:
                    display_cols.append(col)

            display_df = optimal_df[display_cols].head(10)

            # 设置样式
            def color_positive_green(val):
                if isinstance(val, (int, float)) and '去除率' in str(val):
                    color = 'green' if val > 50 else 'orange' if val > 30 else 'red'
                    return f'color: {color}; font-weight: bold'
                return ''

            styled_df = display_df.style.format({
                '综合评分': '{:.2f}',
            }).applymap(color_positive_green)

            for col in display_df.columns:
                if '去除率%' in col:
                    styled_df = styled_df.format({col: '{:.2f}%'})
                elif '预测' in col:
                    styled_df = styled_df.format({col: '{:.3f}'})

            st.dataframe(styled_df, use_container_width=True)

            # 显示图表
            if len(optimal_df) > 0:
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                # 综合评分前5名
                top_species = optimal_df.head(5)

                # 综合评分
                axes[0].barh(range(len(top_species)), top_species['综合评分'], color='skyblue')
                axes[0].set_yticks(range(len(top_species)))
                axes[0].set_yticklabels(top_species['物种'])
                axes[0].set_xlabel('综合评分', fontproperties={'family': 'SimSun', 'size': 12})
                axes[0].set_title('综合评分前5名', fontproperties={'family': 'SimSun', 'size': 14})
                axes[0].grid(True, alpha=0.3)

                # 设置刻度标签字体
                for label in axes[0].get_xticklabels():
                    label.set_fontproperties('SimSun')
                for label in axes[0].get_yticklabels():
                    label.set_fontproperties('SimSun')

                # 各目标去除率对比
                removal_cols = [col for col in optimal_df.columns if '去除率%' in col]
                if removal_cols:
                    # 取前3个物种
                    species_names = top_species['物种'].head(3).tolist()
                    x = np.arange(len(removal_cols))
                    width = 0.25

                    for i, species in enumerate(species_names):
                        species_data = optimal_df[optimal_df['物种'] == species]
                        if not species_data.empty:
                            removal_values = [species_data[col].values[0] for col in removal_cols]
                            axes[1].bar(x + i * width, removal_values, width, label=species)

                    axes[1].set_xticks(x + width)
                    axes[1].set_xticklabels([col.replace('_去除率%', '') for col in removal_cols])
                    axes[1].set_ylabel('去除率 (%)', fontproperties={'family': 'SimSun', 'size': 12})
                    axes[1].set_title('各目标去除率对比', fontproperties={'family': 'SimSun', 'size': 14})
                    axes[1].legend(prop={'family': 'SimSun', 'size': 10})
                    axes[1].grid(True, alpha=0.3)

                    # 设置刻度标签字体
                    for label in axes[1].get_xticklabels():
                        label.set_fontproperties('SimSun')
                    for label in axes[1].get_yticklabels():
                        label.set_fontproperties('SimSun')

                plt.tight_layout()
                st.pyplot(fig)

                # 下载结果
                csv = optimal_df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 下载优化结果",
                    data=csv,
                    file_name=f"optimization_results_{environment}.csv",
                    mime="text/csv"
                )


def show_about():
    st.markdown('<div class="main-header">ℹ️ 关于系统</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    <h3>🌊 水生生物环境响应预测系统</h3>

    <p>本系统基于机器学习算法，用于预测不同条件下水生生物对水质的净化效果，支持多种生物类别（贝类、藻类、牧草等）和多个水质指标（TN、TP、TSS）的预测。</p>

    <h4>📋 主要功能</h4>
    <ul>
        <li><strong>数据探索</strong>: 上传和分析多工作表Excel数据</li>
        <li><strong>可视化分析</strong>: 多种图表展示数据趋势和分布</li>
        <li><strong>模型训练</strong>: 使用多种机器学习算法训练多输出预测模型</li>
        <li><strong>预测分析</strong>: 单次预测和批量预测水质指标</li>
        <li><strong>优化分析</strong>: 寻找最优的水生生物物种和培养条件</li>
    </ul>

    <h4>⚙️ 技术特点</h4>
    <ul>
        <li>支持多工作表Excel文件加载</li>
        <li>多输出回归模型（同时预测多个水质指标）</li>
        <li>自动处理缺失值和异常值</li>
        <li>特征重要性分析</li>
        <li>模型保存和加载功能</li>
        <li>交互式数据可视化</li>
    </ul>

    <h4>📖 使用说明</h4>
    <ol>
        <li><strong>数据准备</strong>: 准备包含多个工作表的Excel文件，每个工作表代表一类实验数据</li>
        <li><strong>数据上传</strong>: 在"数据加载与探索"页面上传Excel文件</li>
        <li><strong>模型训练</strong>: 在"模型训练与评估"页面选择合适的预测目标并训练模型</li>
        <li><strong>预测分析</strong>: 在"预测分析"页面进行单次或批量预测</li>
        <li><strong>优化分析</strong>: 在"优化分析"页面寻找最优物种配置</li>
    </ol>

    <h4>📊 数据格式要求</h4>
    <p>建议的Excel文件结构：</p>
    <ul>
        <li>每个工作表代表一类实验数据</li>
        <li>建议包含的列：时间、温度、盐度、栖息环境、物种类别、物种、TN、TP、TSS</li>
        <li>支持多种列名格式，系统会自动标准化</li>
    </ul>

    <h4>🐠 支持的水生生物</h4>
    <ul>
        <li><strong>贝类</strong>: 香港牡蛎、熊本牡蛎、长牡蛎、翡翠贻贝、三角帆蚌等</li>
        <li><strong>藻类</strong>: 长茎葡萄蕨藻、刺松藻等</li>
        <li><strong>牧草</strong>: 海马齿等</li>
    </ul>

    <hr>
    <p><strong>版本</strong>: 1.0.0<br>
    <strong>最后更新</strong>: 2026年<br>
    <strong>开发团队</strong>: 浙江海洋大学326遗传育种实验室</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    st.markdown('<div class="main-header">🌊 水生生物环境响应预测系统</div>', unsafe_allow_html=True)
    st.markdown("---")

    # 侧边栏导航
    st.sidebar.markdown('<div class="section-header">导航菜单</div>', unsafe_allow_html=True)
    page = st.sidebar.radio(
        "选择功能",
        ["数据加载与探索", "数据可视化", "模型训练与评估",
         "预测分析", "优化分析", "关于系统"],
        label_visibility="collapsed"
    )

    # 页面路由
    if page == "数据加载与探索":
        show_data_exploration()
    elif page == "数据可视化":
        show_data_visualization()
    elif page == "模型训练与评估":
        show_model_training()
    elif page == "预测分析":
        show_prediction()
    elif page == "优化分析":
        show_optimization()
    elif page == "关于系统":
        show_about()


if __name__ == "__main__":
    main()