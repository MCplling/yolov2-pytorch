import numpy as np
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from libs.net import Darknet_19

# 标准 darknet19 前 18 个卷积层 (out_channels, in_channels, kernel_size)
DARKNET19_18 = [
    (32, 3, 3),
    (64, 32, 3),
    (128, 64, 3), (64, 128, 1), (128, 64, 3),
    (256, 128, 3), (128, 256, 1), (256, 128, 3),
    (512, 256, 3), (256, 512, 1), (512, 256, 3), (256, 512, 1), (512, 256, 3),
    (1024, 512, 3), (512, 1024, 1), (1024, 512, 3), (512, 1024, 1), (1024, 512, 3),
]


def parse_layers(data, layer_shapes, num_layers):
    """按 darknet 二进制顺序解析前 num_layers 个卷积层。
    每层顺序: biases, gamma(scale), moving_mean, moving_variance, weights
    权重布局: darknet [out][in][kh][kw] -> TF [kh][kw][in][out]
    """
    layers = []
    pos = 0
    for (out, in_c, k) in layer_shapes[:num_layers]:
        n_b = out
        n_w = out * in_c * k * k
        biases = data[pos:pos + n_b]; pos += n_b
        gamma = data[pos:pos + n_b]; pos += n_b
        moving_mean = data[pos:pos + n_b]; pos += n_b
        moving_var = data[pos:pos + n_b]; pos += n_b
        weights = data[pos:pos + n_w]; pos += n_w
        kernel = weights.reshape(out, in_c, k, k).transpose(2, 3, 1, 0)
        layers.append({
            'biases': biases,
            'gamma': gamma,
            'moving_mean': moving_mean,
            'moving_variance': moving_var,
            'kernel': kernel,
        })
    return layers


def main():
    bin_path = 'darknet19_448.conv.23'
    npz_path = 'darknet19_448.conv.23.npz'

    raw = open(bin_path, 'rb').read()
    print('二进制文件大小: %d 字节' % len(raw))

    layer_shapes = DARKNET19_18
    total_floats = sum(4 * o + o * i * k * k for (o, i, k) in layer_shapes)
    print('前 18 层数据量: %d float32 = %d 字节' % (total_floats, total_floats * 4))

    # 自动检测头部偏移 (partial 文件 = 3 int + 1 size_t 头)
    header_floats = None
    for hf in range(0, 9):
        if (len(raw) - hf * 4) % 4 != 0:
            continue
        n = (len(raw) - hf * 4) // 4
        if n == total_floats:
            header_floats = hf
            break
    if header_floats is None:
        print('ERROR: 未找到完全匹配的头部大小，各偏移对应的数据量:')
        for hf in range(0, 9):
            n = (len(raw) - hf * 4) // 4
            print('  offset=%d float32 -> %d float32 (差 %d)' % (hf, n, n - total_floats))
        sys.exit(1)
    print('检测到头部 = %d float32 (%d 字节)' % (header_floats, header_floats * 4))

    data = np.frombuffer(raw, dtype=np.float32, offset=header_floats * 4)
    layers = parse_layers(data, layer_shapes, 18)

    # 构建 npz (key 与 load_from_npz 期望的 TF 命名一致)
    npz = {}
    for i, l in enumerate(layers):
        npz['%d-convolutional/kernel:0' % i] = l['kernel']
        npz['%d-convolutional/biases:0' % i] = l['biases']
        npz['%d-convolutional/gamma:0' % i] = l['gamma']
        npz['%d-convolutional/moving_mean:0' % i] = l['moving_mean']
        npz['%d-convolutional/moving_variance:0' % i] = l['moving_variance']

    np.savez(npz_path, **npz)
    print('已保存: %s' % npz_path)

    # 校验 npz 的 key 是否齐全
    chk = np.load(npz_path)
    need = set()
    for i in range(18):
        for p in ('kernel', 'biases', 'gamma', 'moving_mean', 'moving_variance'):
            need.add('%d-convolutional/%s:0' % (i, p))
    missing = need - set(chk.files)
    print('npz key 总数: %d, 缺失: %s' % (len(chk.files), missing if missing else '无'))

    # 验证能正确加载回模型
    net2 = Darknet_19(5, 20)
    net2.load_from_npz(npz_path, num_conv=18)
    print('>>> 验证成功: 权重已正确加载进 Darknet_19 (前 18 层)')


if __name__ == '__main__':
    main()
