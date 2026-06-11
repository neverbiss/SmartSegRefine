# import requests

# # 1. 配置请求参数
# url = "https://www.dmxapi.cn/api/user/self"
# system_token = "bs+yxqJLzGTIzC+4b1T+TYEiOpHSBw=="  # 替换为你的系统令牌

# headers = {
#     "Accept": "application/json",
#     "Authorization": f"{system_token}",  # 认证头	
#     "Rix-Api-User": "36060",  # 刚改为你的用户ID，在 个人设置 中获得

# }

# # 2. 发送GET请求
# response = requests.get(url, headers=headers, timeout=10)
# response.raise_for_status()  # 检查请求是否成功

# # 3. 处理响应数据
# data = response.json()
# quota = data["data"]["quota"]  # 获取账户额度
# balance = quota / 500000  # 转换为人民币金额

# # 4. 输出结果
# print(f"账户额度: {quota:,}")
# print(f"人民币余额: ￥{balance:.6f}")

# 导入必要的库
import requests  # 用于发送HTTP请求
import json      # 用于处理JSON数据

# API配置
url = "https://www.dmxapi.cn/v1/chat/completions"
headers = {
    'Accept': 'application/json',
    'Authorization': 'sk-Ftcopr7reigvVLbXOIiWuvIACHOIhdPOpO43XvEyeAb6aw2s',  # 替换为您的API密钥
    'Content-Type': 'application/json'
}

# 构建请求数据
payload = json.dumps({
    "model": "qwen3-vl-plus",                    # 使用的AI模型
    "messages": [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "你是什么模型？你的视觉处理能力怎么样"
        }
    ]
})

# 发送POST请求到API
response = requests.post(url, headers=headers, data=payload)

# 打印格式化的JSON响应结果
response_json = response.json()
print(json.dumps(response_json, indent=2, ensure_ascii=False))