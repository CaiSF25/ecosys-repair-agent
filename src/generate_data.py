import pandas as pd
import numpy as np
import os


def generate_ecological_restoration_test_data():
    """生成生态修复区观测模拟测试数据"""

    # 明确指定项目根目录的绝对路径
    PROJECT_ROOT = r"E:\project\ecosys-repair-agent"
    # 指定数据目录的绝对路径
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "simulated")

    # 创建输出目录（如果不存在）
    os.makedirs(DATA_DIR, exist_ok=True)

    # 设置输出文件的完整绝对路径
    output_path = os.path.join(DATA_DIR, "生态修复区观测数据.xlsx")

    # 打印路径以便确认
    print(f"数据将保存到：{output_path}")

    # 生成时间范围：1990-2023年
    years = list(range(1990, 2024))
    n_years = len(years)

    # 设置随机种子保证结果可重现
    np.random.seed(42)

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:

        # Sheet 1: 生态系统结构
        structure_data = {
            '年份': years,
            '植被覆盖度_%': np.clip(np.linspace(25, 85, n_years) + np.random.normal(0, 5, n_years), 0, 100),
            '生物多样性指数': np.clip(np.linspace(1.2, 2.8, n_years) + np.random.normal(0, 0.3, n_years), 0.5, 3.5),
            '森林覆盖率_%': np.clip(np.linspace(15, 65, n_years) + np.random.normal(0, 4, n_years), 0, 80),
            '湿地面积占比_%': np.clip(np.linspace(2, 12, n_years) + np.random.normal(0, 1, n_years), 0, 15),
            '景观破碎化指数': np.clip(np.linspace(0.8, 0.3, n_years) + np.random.normal(0, 0.1, n_years), 0.1, 1.0)
        }

        structure_df = pd.DataFrame(structure_data)

        # 修复：在DataFrame创建后添加缺失值
        for col in ['植被覆盖度_%', '生物多样性指数']:
            missing_idx = np.random.choice(n_years, size=3, replace=False)
            for idx in missing_idx:
                structure_df.loc[idx, col] = np.nan

        structure_df.to_excel(writer, sheet_name='生态系统结构', index=False)

        # Sheet 2: 生态系统质量
        quality_data = {
            '年份': years,
            '土壤有机质含量_g/kg': np.clip(np.linspace(12, 28, n_years) + np.random.normal(0, 2, n_years), 5, 35),
            '水源涵养能力_万m³': np.clip(np.linspace(50, 180, n_years) + np.random.normal(0, 15, n_years), 30, 250),
            '水土流失模数_t/km²': np.clip(np.linspace(2800, 800, n_years) + np.random.normal(0, 200, n_years), 500,
                                          3500),
            '空气质量优良天数_天': np.clip(np.linspace(280, 320, n_years) + np.random.normal(0, 10, n_years), 250, 365),
            '地表水水质指数': np.clip(np.linspace(3.8, 6.5, n_years) + np.random.normal(0, 0.5, n_years), 2, 8)
        }

        quality_df = pd.DataFrame(quality_data)
        quality_df.to_excel(writer, sheet_name='生态系统质量', index=False)

        # Sheet 3: 生态系统服务
        service_data = {
            '年份': years,
            '碳储存量_万吨': np.clip(np.linspace(50, 150, n_years) + np.random.normal(0, 10, n_years), 30, 200),
            '水源供给量_亿m³': np.clip(np.linspace(2.5, 6.8, n_years) + np.random.normal(0, 0.5, n_years), 1.5, 8.0),
            '土壤保持量_万吨': np.clip(np.linspace(120, 350, n_years) + np.random.normal(0, 25, n_years), 80, 400),
            '气候调节价值_亿元': np.clip(np.linspace(3.2, 8.5, n_years) + np.random.normal(0, 0.8, n_years), 2.0, 10.0),
            '旅游休闲人次_万人次': np.clip(np.linspace(15, 85, n_years) + np.random.normal(0, 8, n_years), 10, 120)
        }

        service_df = pd.DataFrame(service_data)
        service_df.to_excel(writer, sheet_name='生态系统服务', index=False)

        # Sheet 4: 生态系统变化驱动力
        driver_data = {
            '年份': years,
            '降水量_mm': np.clip(650 + np.sin(np.arange(n_years) * 0.5) * 150 + np.random.normal(0, 50, n_years), 400,
                                 900),
            '平均气温_°C': np.clip(12.5 + np.arange(n_years) * 0.03 + np.random.normal(0, 0.8, n_years), 10, 16),
            '人类活动强度指数': np.clip(np.linspace(0.7, 0.3, n_years) + np.random.normal(0, 0.1, n_years), 0.1, 0.9),
            '生态修复投入_万元': np.clip(np.linspace(500, 2500, n_years) + np.random.normal(0, 200, n_years), 300,
                                         3000),
            '政策法规完善度': np.clip(np.linspace(0.3, 0.9, n_years) + np.random.normal(0, 0.05, n_years), 0.2, 1.0)
        }

        driver_df = pd.DataFrame(driver_data)

        # 添加一些异常值
        driver_df.loc[10, '降水量_mm'] = 350  # 模拟干旱年份
        driver_df.loc[15, '降水量_mm'] = 950  # 模拟洪涝年份

        driver_df.to_excel(writer, sheet_name='生态系统变化驱动力', index=False)

    print(f"✅ 模拟数据已成功生成到: {output_path}")
    print("\n📊 数据概况:")
    print(f"- 时间范围: {years[0]}年 - {years[-1]}年 (共{len(years)}年)")
    print(f"- 生态系统结构: {len(structure_df.columns) - 1}个指标")
    print(f"- 生态系统质量: {len(quality_df.columns) - 1}个指标")
    print(f"- 生态系统服务: {len(service_df.columns) - 1}个指标")
    print(f"- 生态系统变化驱动力: {len(driver_df.columns) - 1}个指标")
    print(
        f"- 总指标数: {len(structure_df.columns) + len(quality_df.columns) + len(service_df.columns) + len(driver_df.columns) - 4}个")

    return output_path


def generate_multiple_region_data():
    """生成多个区域的测试数据，用于测试文件夹读取功能"""

    # 明确指定项目根目录的绝对路径
    PROJECT_ROOT = r"E:\project\ecosys-repair-agent"
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "simulated")
    os.makedirs(DATA_DIR, exist_ok=True)

    regions = ['华北平原', '华东丘陵', '华南湿地', '西北草原']

    for region in regions:
        # 为每个区域生成略有差异的数据
        np.random.seed(42 + regions.index(region))  # 不同的随机种子

        years = list(range(1990, 2024))
        n_years = len(years)

        data = {
            '年份': years,
            f'{region}_植被指数': np.clip(np.linspace(0.3, 0.8, n_years) + np.random.normal(0, 0.1, n_years), 0.1, 0.9),
            f'{region}_土壤质量': np.clip(np.linspace(0.4, 0.9, n_years) + np.random.normal(0, 0.08, n_years), 0.2,
                                          1.0),
            f'{region}_水资源量': np.clip(np.linspace(50, 200, n_years) + np.random.normal(0, 20, n_years), 20, 250)
        }

        df = pd.DataFrame(data)
        csv_path = os.path.join(DATA_DIR, f'{region}_监测数据.csv')
        df.to_csv(csv_path, index=False)
        print(f"✅ 生成 {region} CSV数据: {csv_path}")

    print("\n🎯 多区域数据生成完成！可用于测试 read_folder() 函数")


def validate_data_loader():
    """验证数据加载器是否能正确读取生成的测试数据"""
    try:
        import sys
        sys.path.append('.')

        from src.data_loader import read_excel_file, read_folder

        # 使用绝对路径
        PROJECT_ROOT = r"E:\project\ecosys-repair-agent"
        DATA_FOLDER = os.path.join(PROJECT_ROOT, "data", "raw", "simulated")
        file_path = os.path.join(DATA_FOLDER, '生态修复区观测数据.xlsx')

        print("\n" + "=" * 60)
        print("🧪 数据加载验证结果")
        print("=" * 60)

        # 测试单文件读取
        print("1. 测试单Excel文件读取...")
        df = read_excel_file(file_path, sheet_names=None)

        print(f"✅ 成功读取文件: {file_path}")
        print(f"📈 数据形状: {df.shape}")
        print(f"⏰ 时间索引范围: {df.index.min()} 到 {df.index.max()}")
        print(f"🔢 总指标数: {len(df.columns)}")

        # 显示各sheet的指标数量
        sheet_indicators = {}
        for col in df.columns:
            if '::' in col:
                sheet_name = col.split('::')[0]
                if sheet_name not in sheet_indicators:
                    sheet_indicators[sheet_name] = 0
                sheet_indicators[sheet_name] += 1

        print("\n📋 各Sheet指标分布:")
        for sheet, count in sheet_indicators.items():
            print(f"   - {sheet}: {count}个指标")

        # 检查缺失值
        missing_values = df.isnull().sum().sum()
        print(f"❓ 缺失值总数: {missing_values}")

        print("\n👀 前5年数据预览:")
        print(df.head())

        # 测试文件夹读取
        print("\n2. 测试文件夹读取功能...")
        # 修复：修改参数名 sheet_names -> sheet_name
        folder_df = read_folder(DATA_FOLDER, file_pattern=['.xlsx', '.csv'])
        print(f"✅ 文件夹读取成功，数据形状: {folder_df.shape}")

        return True

    except Exception as e:
        print(f"❌ 数据加载验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🌱 开始生成生态修复区测试数据...")

    # 生成主Excel文件（多sheet）
    data_file = generate_ecological_restoration_test_data()

    # 生成多个CSV文件（多区域）
    generate_multiple_region_data()

    # 验证数据加载
    print("\n🔍 正在验证数据加载器...")
    success = validate_data_loader()

    if success:
        print("\n🎉 所有测试数据生成和验证完成！")
        print("\n💡 生成的文件位置:")
        PROJECT_ROOT = r"E:\project\ecosys-repair-agent"
        DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "simulated")
        print(f"📁 主数据文件: {os.path.join(DATA_DIR, '生态修复区观测数据.xlsx')}")
        print(f"📁 CSV数据文件: {DATA_DIR}\\*_监测数据.csv")
    else:
        print("\n⚠️ 数据验证失败，请检查错误信息")