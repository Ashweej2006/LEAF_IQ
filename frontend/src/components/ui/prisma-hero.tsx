import { motion, useInView } from "framer-motion";
import { ArrowDown, BarChart3 } from "lucide-react";
import { useRef } from "react";

/* ---------------- WordsPullUp ---------------- */
interface WordsPullUpProps {
  text: string;
  className?: string;
  showAsterisk?: boolean;
  style?: React.CSSProperties;
}

export const WordsPullUp = ({
  text,
  className = "",
  showAsterisk = false,
  style,
}: WordsPullUpProps) => {
  const ref = useRef<HTMLDivElement>(null);
  const isInView = useInView(ref, { once: true });
  const words = text.split(" ");

  return (
    <div ref={ref} className={`inline-flex flex-wrap ${className}`} style={style}>
      {words.map((word, i) => {
        const isLast = i === words.length - 1;
        return (
          <motion.span
            key={i}
            initial={{ y: 20, opacity: 0 }}
            animate={isInView ? { y: 0, opacity: 1 } : {}}
            transition={{ duration: 0.6, delay: i * 0.08, ease: [0.16, 1, 0.3, 1] }}
            className="inline-block relative"
            style={{ marginRight: isLast ? 0 : "0.25em" }}
          >
            {word}
            {showAsterisk && isLast && (
              <span className="absolute top-[0.65em] -right-[0.3em] text-[0.31em]">*</span>
            )}
          </motion.span>
        );
      })}
    </div>
  );
};

/* ---------------- WordsPullUpMultiStyle ---------------- */
interface Segment {
  text: string;
  className?: string;
}

interface WordsPullUpMultiStyleProps {
  segments: Segment[];
  className?: string;
  style?: React.CSSProperties;
}

export const WordsPullUpMultiStyle = ({
  segments,
  className = "",
  style,
}: WordsPullUpMultiStyleProps) => {
  const ref = useRef<HTMLDivElement>(null);
  const isInView = useInView(ref, { once: true });

  const words: { word: string; className?: string }[] = [];
  segments.forEach((seg) => {
    seg.text.split(" ").forEach((w) => {
      if (w) words.push({ word: w, className: seg.className });
    });
  });

  return (
    <div ref={ref} className={`inline-flex flex-wrap justify-center ${className}`} style={style}>
      {words.map((w, i) => (
        <motion.span
          key={i}
          initial={{ y: 20, opacity: 0 }}
          animate={isInView ? { y: 0, opacity: 1 } : {}}
          transition={{ duration: 0.6, delay: i * 0.08, ease: [0.16, 1, 0.3, 1] }}
          className={`inline-block ${w.className ?? ""}`}
          style={{ marginRight: "0.25em" }}
        >
          {w.word}
        </motion.span>
      ))}
    </div>
  );
};

/* ---------------- PrismaHero ---------------- */
interface PrismaHeroProps {
  title?: string;
  description?: string;
  primaryLabel?: string;
  onPrimaryClick?: () => void;
  secondaryLabel?: string;
  onSecondaryClick?: () => void;
  videoSrc?: string;
  metaLabel?: string;
}

const DEFAULT_VIDEO_SRC =
  "https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260405_170732_8a9ccda6-5cff-4628-b164-059c500a2b41.mp4";

const PrismaHero = ({
  title = "LEAF_IQ",
  description = "Offline coastal crop disease detection powered by MobileNetV3-Large ONNX classifiers, Grad-CAM attention visualization, and verified ICAR & state agricultural university prevention steps.",
  primaryLabel = "Dashboard",
  onPrimaryClick,
  secondaryLabel = "Metrics",
  onSecondaryClick,
  videoSrc = DEFAULT_VIDEO_SRC,
  metaLabel,
}: PrismaHeroProps) => {
  return (
    <section id="hero" className="h-screen w-full bg-[#080807] p-2 sm:p-3">
      <div className="relative h-full w-full overflow-hidden rounded-2xl border border-[#262620] bg-[#0B0B09] md:rounded-[2rem]">
        {/* Offline fallback animated gradient atmosphere underneath the video */}
        <div
          className="pointer-events-none absolute inset-0 animate-aurora-drift"
          style={{
            background:
              "radial-gradient(60% 55% at 22% 28%, rgba(225,224,204,0.14) 0%, rgba(132,173,130,0.09) 35%, transparent 70%), radial-gradient(50% 60% at 82% 70%, rgba(132,173,130,0.16) 0%, rgba(35,40,30,0.35) 45%, transparent 75%), linear-gradient(150deg, #0b0c09 0%, #151712 48%, #090a08 100%)",
          }}
        />

        {/* Background video (plays when reachable; graceful fallback offline) */}
        <video
          autoPlay
          loop
          muted
          playsInline
          className="absolute inset-0 h-full w-full object-cover opacity-80"
          src={videoSrc}
        />

        {/* Noise overlay */}
        <div className="noise-overlay pointer-events-none absolute inset-0 opacity-[0.65] mix-blend-overlay" />

        {/* Gradient overlay */}
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-black/45 via-black/15 to-black/80" />

        {/* Subtle offline badge */}
        {metaLabel && (
          <motion.div
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.3 }}
            className="absolute left-5 top-5 z-20 hidden rounded-full border border-[#35342C] bg-black/70 px-3.5 py-1.5 text-[11px] font-medium uppercase tracking-[0.12em] text-[#E1E0CC]/80 backdrop-blur-sm sm:block md:left-10 md:top-6"
          >
            {metaLabel}
          </motion.div>
        )}

        {/* Hero content */}
        <div className="absolute bottom-0 left-0 right-0 z-10 px-5 pb-4 sm:px-7 md:px-10 md:pb-6">
          <div className="grid grid-cols-12 items-end gap-6">
            <div className="col-span-12 lg:col-span-8">
              <h1
                className="font-medium leading-[0.84] tracking-[-0.07em] text-[20vw] sm:text-[18vw] md:text-[16vw] lg:text-[13.5vw] xl:text-[13vw]"
                style={{ color: "#E1E0CC" }}
              >
                <WordsPullUp text={title} showAsterisk />
              </h1>
            </div>

            <div className="col-span-12 flex flex-col gap-5 pb-4 lg:col-span-4 lg:pb-8">
              <motion.p
                initial={{ y: 20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                transition={{ duration: 0.8, delay: 0.45, ease: [0.16, 1, 0.3, 1] }}
                className="text-xs text-[#E1E0CC]/75 sm:text-sm md:text-[15px]"
                style={{ lineHeight: 1.45 }}
              >
                {description}
              </motion.p>

              {/* Only two actions on the hero: Dashboard & Metrics */}
              <motion.div
                initial={{ y: 20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                transition={{ duration: 0.8, delay: 0.65, ease: [0.16, 1, 0.3, 1] }}
                className="flex flex-wrap items-center gap-3"
              >
                <button
                  type="button"
                  onClick={onPrimaryClick}
                  className="group inline-flex items-center gap-3 rounded-full bg-[#E1E0CC] py-1.5 pl-6 pr-1.5 text-sm font-semibold text-black transition-all hover:bg-[#ecebd9] sm:text-base"
                >
                  {primaryLabel}
                  <span className="flex h-9 w-9 items-center justify-center rounded-full bg-black transition-transform group-hover:translate-y-0.5 sm:h-10 sm:w-10">
                    <ArrowDown className="h-4 w-4" style={{ color: "#E1E0CC" }} />
                  </span>
                </button>

                <button
                  type="button"
                  onClick={onSecondaryClick}
                  className="group inline-flex items-center gap-2.5 rounded-full border border-[#E1E0CC]/35 bg-black/55 py-1.5 pl-5 pr-1.5 text-sm font-medium text-[#E1E0CC] backdrop-blur-sm transition-all hover:border-[#E1E0CC] hover:bg-black/80 sm:text-base"
                >
                  {secondaryLabel}
                  <span className="flex h-9 w-9 items-center justify-center rounded-full border border-[#E1E0CC]/25 bg-[#141411] transition-transform group-hover:scale-105 sm:h-10 sm:w-10">
                    <BarChart3 className="h-4 w-4 text-[#E1E0CC]" />
                  </span>
                </button>
              </motion.div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};

export { PrismaHero };
