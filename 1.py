import csv


def convert_data(input_file, output_file):
    with open(input_file, 'r', newline='') as infile, \
            open(output_file, 'w', newline='') as outfile:

        reader = csv.DictReader(infile)
        fieldnames = reader.fieldnames
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)

        writer.writeheader()

        for row in reader:
            # 转换 effective_balance (32000000000 -> 32.0)
            if row['effective_balance'] == '32000000000':
                row['effective_balance'] = '32.0'
            else:
                row['effective_balance'] = '0.0'

            # 转换 Burnt Fees 格式
            # 原始值看起来是 wei 单位，需要转换为 ether (1 ether = 1e18 wei)
            try:
                burnt_fees_wei = int(row['Burnt Fees'])
                burnt_fees_ether = burnt_fees_wei / 10 ** 18
                # 格式化保留足够的小数位
                row['Burnt Fees'] = f"{burnt_fees_ether:.18f}".rstrip('0').rstrip(
                    '.') if '.' in f"{burnt_fees_ether:.18f}" else f"{burnt_fees_ether:.18f}"
            except ValueError:
                # 如果转换失败，保持原始值
                pass

            writer.writerow(row)


if __name__ == "__main__":
    # 假设输入文件名为 input.csv，输出文件名为 output.csv
    convert_data('largeData.csv', 'output.csv')
    print("数据转换完成！")
