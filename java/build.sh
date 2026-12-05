#!/usr/bin/env bash
# 编译推理内核与对话层（纯 Java，零第三方依赖）。
#
# 目录约定：
#   java/src/main/java/...   推理内核（llm）+ 对话/指令层（core.chat、core.bridge）
#   java/javatest/           测试/基准程序
#
# 只依赖 JDK 17（含 jdk.incubator.vector 的 Vector API），不需要 gdx / joml /
# 任何游戏侧代码，因此可以直接 `bash build.sh` 全量构建。
#
# 用法：
#   bash build.sh            # 全量（主源码 + 测试）
#   bash build.sh ai         # 只编译主源码
#   bash build.sh test       # 只编译测试（主源码产物需已存在）

set -euo pipefail

cd "$(dirname "$0")"

# 找 javac：JAVAC 环境变量 > JAVA_HOME > 常见安装位置 > PATH。
# 优先不用 PATH 上的 javac，因为 Oracle 的 javapath 转发 shim 可能不带
# jdk.incubator.vector，会把编译打回标量路径。
pick_javac() {
    if [ -n "${JAVAC:-}" ] && [ -x "$JAVAC" ]; then echo "$JAVAC"; return; fi
    for home in "${JAVA_HOME:-}" \
                "/c/Program Files/Java/jdk-17" "/c/Program Files/Java/jdk-21" \
                /c/Program\ Files/Java/jdk-2* /c/Program\ Files/Java/latest \
                /usr/lib/jvm/*17* /usr/lib/jvm/*21* /usr/lib/jvm/*2[0-9]*; do
        [ -n "$home" ] || continue
        if [ -x "$home/bin/javac" ]; then echo "$home/bin/javac"; return; fi
    done
    command -v javac 2>/dev/null || echo ""
}
JAVAC="$(pick_javac)"
if [ -z "$JAVAC" ]; then
    echo "找不到 javac：请安装 JDK 17+，或用 JAVAC=/path/to/javac 指定。" >&2
    exit 1
fi
echo "javac: $JAVAC"

AI_SRC="src/main/java"
TEST_SRC="javatest"

OUT="out"
CLS_AI="$OUT/classes"
CLS_TEST="$OUT/javatest"

COMMON=(--release 17 --add-modules jdk.incubator.vector -encoding UTF-8 -nowarn)

step="${1:-all}"

if [ "$step" = "all" ] || [ "$step" = "ai" ]; then
    echo "[1/2] 编译主源码 -> $CLS_AI"
    rm -rf "$CLS_AI"; mkdir -p "$CLS_AI"
    find "$AI_SRC" -name "*.java" > "$OUT/_ai_srcs.txt"
    "$JAVAC" "${COMMON[@]}" -d "$CLS_AI" @"$OUT/_ai_srcs.txt"
    # 资源要一起进 classpath，否则 BotPhrasebook 的 getResourceAsStream 拿到 null，
    # 短语表静默退化成空表——编译能过、测试全绿，线上却悄悄少了这一层。
    if [ -d "src/main/resources" ]; then
        cp -r "src/main/resources/." "$CLS_AI/"
    fi
fi

if [ "$step" = "all" ] || [ "$step" = "test" ]; then
    echo "[2/2] 编译测试 -> $CLS_TEST"
    rm -rf "$CLS_TEST"; mkdir -p "$CLS_TEST"
    find "$TEST_SRC" -name "*.java" > "$OUT/_test_srcs.txt"
    "$JAVAC" "${COMMON[@]}" -cp "$CLS_AI" -d "$CLS_TEST" @"$OUT/_test_srcs.txt"
fi

echo "OK"
