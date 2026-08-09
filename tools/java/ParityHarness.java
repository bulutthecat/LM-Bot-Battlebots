import java.io.BufferedReader;
import java.io.FileReader;
import java.lang.reflect.Field;
import java.util.StringTokenizer;

import arena.BotInfo;
import arena.Bullet;
import arena.TestState;
import bots.ClankerBot;

/**
 * Replays game states captured from the Python simulator through the exported
 * {@link ClankerBot} and checks that both sides produce the same observation
 * vector and the same action.
 *
 * <p>The observation is read back out of the bot by reflection so that the
 * shipped bot needs no test hooks in it. Run via
 * {@code tools/parity_check.py}, which generates the fixture and invokes this
 * class.</p>
 */
public final class ParityHarness {

    private ParityHarness() {
    }

    /**
     * @param args single argument: path to the fixture file
     * @throws Exception if the fixture cannot be read or the bot cannot be probed
     */
    public static void main(String[] args) throws Exception {
        BufferedReader in = new BufferedReader(new FileReader(args[0]));
        int cases = Integer.parseInt(in.readLine().trim());
        int obsDim = Integer.parseInt(in.readLine().trim());

        ClankerBot bot = new ClankerBot();
        Field fObs = ClankerBot.class.getDeclaredField("obs");
        Field fOut = ClankerBot.class.getDeclaredField("out");
        Field fPrev = ClankerBot.class.getDeclaredField("prevAction");
        Field fSince = ClankerBot.class.getDeclaredField("framesSinceShot");
        Field fLoaded = ClankerBot.class.getDeclaredField("loaded");
        fObs.setAccessible(true);
        fOut.setAccessible(true);
        fPrev.setAccessible(true);
        fSince.setAccessible(true);
        fLoaded.setAccessible(true);
        if (!fLoaded.getBoolean(null)) {
            System.out.println("FAIL weights did not decode");
            System.exit(1);
        }

        double worstFeature = 0.0;
        int worstFeatureIndex = -1;
        int worstCase = -1;
        double worstLogit = 0.0;
        int actionMismatches = 0;
        int firstMismatch = -1;

        for (int c = 0; c < cases; c++) {
            StringTokenizer st = new StringTokenizer(in.readLine());
            double meX = Double.parseDouble(st.nextToken());
            double meY = Double.parseDouble(st.nextToken());
            boolean shotOK = st.nextToken().equals("1");
            int prevAction = Integer.parseInt(st.nextToken());
            double framesSinceShot = Double.parseDouble(st.nextToken());
            int expectedBest = Integer.parseInt(st.nextToken());

            BotInfo me = TestState.bot(meX, meY, 0, 9, false);

            st = new StringTokenizer(in.readLine());
            int nLive = Integer.parseInt(st.nextToken());
            BotInfo[] live = new BotInfo[nLive];
            for (int i = 0; i < nLive; i++) {
                double x = Double.parseDouble(st.nextToken());
                double y = Double.parseDouble(st.nextToken());
                int lm = Integer.parseInt(st.nextToken());
                live[i] = TestState.bot(x, y, i + 1, lm, false);
            }

            st = new StringTokenizer(in.readLine());
            int nDead = Integer.parseInt(st.nextToken());
            BotInfo[] dead = new BotInfo[nDead];
            for (int i = 0; i < nDead; i++) {
                double x = Double.parseDouble(st.nextToken());
                double y = Double.parseDouble(st.nextToken());
                dead[i] = TestState.bot(x, y, 100 + i, 9, true);
            }

            st = new StringTokenizer(in.readLine());
            int nBullets = Integer.parseInt(st.nextToken());
            Bullet[] bullets = new Bullet[nBullets];
            for (int i = 0; i < nBullets; i++) {
                double x = Double.parseDouble(st.nextToken());
                double y = Double.parseDouble(st.nextToken());
                double vx = Double.parseDouble(st.nextToken());
                double vy = Double.parseDouble(st.nextToken());
                bullets[i] = new Bullet(x, y, vx, vy);
            }

            st = new StringTokenizer(in.readLine());
            double[] expectedObs = new double[obsDim];
            for (int i = 0; i < obsDim; i++) {
                expectedObs[i] = Double.parseDouble(st.nextToken());
            }
            st = new StringTokenizer(in.readLine());
            double[] expectedLogits = new double[Integer.parseInt(st.nextToken())];
            for (int i = 0; i < expectedLogits.length; i++) {
                expectedLogits[i] = Double.parseDouble(st.nextToken());
            }

            fPrev.setInt(bot, prevAction);
            fSince.setDouble(bot, framesSinceShot);
            // The bot samples its action, so compare the network's output
            // rather than the draw: the observation and the logits are the
            // whole of what the port has to get right.
            bot.getMove(me, shotOK, live, dead, bullets);

            float[] got = (float[]) fObs.get(bot);
            for (int i = 0; i < obsDim; i++) {
                double diff = Math.abs(got[i] - expectedObs[i]);
                if (diff > worstFeature) {
                    worstFeature = diff;
                    worstFeatureIndex = i;
                    worstCase = c;
                }
            }
            float[] logits = (float[]) fOut.get(bot);
            int best = 0;
            for (int i = 0; i < logits.length; i++) {
                worstLogit = Math.max(worstLogit, Math.abs(logits[i] - expectedLogits[i]));
                if (logits[i] > logits[best]) {
                    best = i;
                }
            }
            if (best != expectedBest) {
                actionMismatches++;
                if (firstMismatch < 0) {
                    firstMismatch = c;
                }
            }
        }
        in.close();

        System.out.println("cases " + cases);
        System.out.println("max_feature_diff " + worstFeature
                + " at feature " + worstFeatureIndex + " case " + worstCase);
        System.out.println("max_logit_diff " + worstLogit);
        System.out.println("preferred_action_mismatches " + actionMismatches
                + " first " + firstMismatch);
        System.out.println((worstFeature < 1e-4 && worstLogit < 1e-3
                && actionMismatches == 0) ? "PASS" : "FAIL");
        benchmark(bot);
    }

    /**
     * Times {@code getMove} on a worst-case board -- a full field with every
     * bullet slot in play -- and reports how much of the arena's per-round CPU
     * limit a whole round would consume.
     *
     * @param bot the bot to time
     */
    private static void benchmark(ClankerBot bot) {
        int n = arena.BattleBotArena.NUM_BOTS;
        BotInfo me = TestState.bot(500, 350, 0, 9, false);
        BotInfo[] live = new BotInfo[n - 3];
        for (int i = 0; i < live.length; i++) {
            live[i] = TestState.bot(60 + i * 90, 100 + i * 40, i + 1, (i % 8) + 1, false);
        }
        BotInfo[] dead = new BotInfo[2];
        for (int i = 0; i < dead.length; i++) {
            dead[i] = TestState.bot(300 + i * 200, 500, 50 + i, 9, true);
        }
        Bullet[] bullets = new Bullet[n * 4];
        for (int i = 0; i < bullets.length; i++) {
            double vx = (i % 2 == 0) ? 6 : 0;
            double vy = (i % 2 == 0) ? 0 : -6;
            bullets[i] = new Bullet(20 + i * 23, 30 + i * 15, vx, vy);
        }

        int rounds = arena.BattleBotArena.TIME_LIMIT * 30;
        for (int i = 0; i < rounds; i++) {
            bot.getMove(me, true, live, dead, bullets);        // let the JIT settle
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < rounds; i++) {
            bot.getMove(me, true, live, dead, bullets);
        }
        double perFrameNs = (System.nanoTime() - t0) / (double) rounds;
        double roundSeconds = perFrameNs * rounds / 1e9;
        System.out.printf("cpu %.1f us/frame, %.3f s per %d-frame round, "
                        + "%.1f%% of the %.1f s limit%n",
                perFrameNs / 1000.0, roundSeconds, rounds,
                100.0 * roundSeconds / arena.BattleBotArena.PROCESSOR_LIMIT,
                arena.BattleBotArena.PROCESSOR_LIMIT);
    }
}
