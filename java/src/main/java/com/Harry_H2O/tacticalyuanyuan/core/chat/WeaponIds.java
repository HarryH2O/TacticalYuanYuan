package com.Harry_H2O.tacticalyuanyuan.core.chat;

/**
 * 语料槽位里的武器/投掷物名 → 宿主注册表 ID。
 * <p>
 * 语料只允许 4 个封闭武器名（{@code 步枪 狙 冲锋 手枪}），它们不是注册表 ID，
 * 必须由宿主侧配置映射到真实枪械（物品 ID 随整合包而变，写死在库里等于埋雷）。
 * 因此这里只给「默认值 + 可覆盖」：默认值是常见枪械 ID，
 * 宿主可以通过 {@link #override(String, String)} 换成自己整合包里的枪。
 * <p>
 * 投掷物同理，默认给三个常见 ID，可覆盖。
 *
 * @author Harry_H2O
 */
public final class WeaponIds {

    /** 烟雾弹默认 ID。 */
    public static final String SMOKE = "lrtactical:smoke_grenade";

    /** 闪光弹默认 ID。 */
    public static final String FLASH = "lrtactical:flash_grenade";

    /** 破片手雷默认 ID（未内置该名时投掷会被静默跳过）。 */
    public static final String FRAG = "lrtactical:frag_grenade";

    /** 槽位名 → 注册表 ID。 */
    private static final java.util.Map<String, String> GUNS = new java.util.concurrent.ConcurrentHashMap<>();

    static {
        GUNS.put("步枪", "tacz:m4a1");
        GUNS.put("狙", "tacz:awm");
        GUNS.put("冲锋", "tacz:mp5");
        GUNS.put("手枪", "tacz:glock");
    }

    private WeaponIds() {
    }

    /**
     * 解析武器槽位。
     *
     * @param slot 槽位名（如 {@code 步枪}）
     * @return 注册表 ID；未知名返回 {@code null}
     */
    public static String resolve(String slot) {
        return slot == null ? null : GUNS.get(slot);
    }

    /**
     * 覆盖某个武器槽位的映射（宿主按整合包调整）。
     *
     * @param slot 槽位名（如 {@code 步枪}）
     * @param id   注册表 ID（如 {@code mypack:ak47}）
     */
    public static void override(String slot, String id) {
        if (slot != null && id != null && !id.isBlank()) {
            GUNS.put(slot, id);
        }
    }
}
