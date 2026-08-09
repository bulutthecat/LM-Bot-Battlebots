package arena;

/**
 * Test-only factory that lives in the <i>arena</i> package so it can reach
 * {@link BotInfo}'s protected constructor and setters. Used by the parity
 * harness to rebuild game states captured from the Python simulator.
 *
 * <p>This is not a bot and is never loaded by the arena.</p>
 */
public final class TestState {

    private TestState() {
    }

    /**
     * Builds a BotInfo the way the arena would.
     *
     * @param x        top-left x
     * @param y        top-left y
     * @param botNum   id
     * @param lastMove the arena move constant this bot last played
     * @param dead     true to mark it as a corpse
     * @return a populated BotInfo
     */
    public static BotInfo bot(double x, double y, int botNum, int lastMove, boolean dead) {
        BotInfo b = new BotInfo(x, y, botNum, "T" + botNum);
        b.setX(x);
        b.setY(y);
        b.setLastMove(lastMove);
        if (dead) {
            b.killed("test");
        }
        return b;
    }
}
