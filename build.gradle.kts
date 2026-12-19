import java.net.URI
import java.security.MessageDigest
import java.util.Properties

plugins { `java-library` }

group = "org.measly"
version = "0.1.0-SNAPSHOT"

java { toolchain { languageVersion = JavaLanguageVersion.of(25) } }

repositories { mavenCentral() }

dependencies {
    compileOnly(libs.djl.api)
    compileOnly(libs.slf4j.api)

    testImplementation(libs.djl.api)
    testImplementation(platform(libs.junit.bom))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.junit.platform.launcher)
    testRuntimeOnly(libs.slf4j.simple)
}

/** Downloads one pinned file and refuses to produce it unless the SHA-256 matches. */
@CacheableTask
abstract class FetchPinned : DefaultTask() {
    @get:Input abstract val url: Property<String>
    @get:Input abstract val sha256: Property<String>
    @get:Input abstract val fileName: Property<String>
    @get:Input abstract val resourceDir: Property<String>
    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun fetch() {
        val bytes = URI(url.get()).toURL().openStream().use { it.readBytes() }
        val actual = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        check(actual == sha256.get()) { "SHA-256 mismatch for ${url.get()}: expected ${sha256.get()}, got $actual" }
        val target = outputDir.get().asFile.resolve("${resourceDir.get()}/${fileName.get()}")
        target.parentFile.mkdirs()
        target.writeBytes(bytes)
    }
}

val pins = Properties().apply { file("litert-binaries.properties").inputStream().use { load(it) } }
val litertVersion = pins.getProperty("version")!!
val platforms = pins.stringPropertyNames().filter { it.endsWith(".path") }.map { it.removeSuffix(".path") }.sorted()

val fetchTasks = platforms.associateWith { platform ->
    val path = pins.getProperty("$platform.path")!!
    tasks.register<FetchPinned>("fetchLiteRt-$platform") {
        group = "litert"
        description = "Downloads and verifies LiteRT $litertVersion for $platform."
        url = "${pins.getProperty("baseUrl")}/$litertVersion/$path"
        sha256 = pins.getProperty("$platform.sha256")!!
        fileName = path.substringAfterLast('/')
        resourceDir = "native/$platform"
        outputDir = layout.buildDirectory.dir("litert/$platform")
    }
}

// One jar per platform holding only Google's file, so the main jar stays pure Java.
val nativeJars = platforms.map { platform ->
    tasks.register<Jar>("nativeJar-$platform") {
        group = "litert"
        archiveClassifier = platform
        from(fetchTasks.getValue(platform))
        manifest { attributes("LiteRT-Version" to litertVersion, "LiteRT-SHA-256" to pins.getProperty("$platform.sha256")) }
    }
}
tasks.register("nativeJars") { group = "litert"; dependsOn(nativeJars) }

tasks.processResources {
    inputs.property("litertVersion", litertVersion)
    val v = litertVersion
    filesMatching("**/litert-engine.properties") { expand("litertVersion" to v) }
}

val hostPlatform = run {
    val os = System.getProperty("os.name").lowercase()
    val arm = System.getProperty("os.arch") in listOf("aarch64", "arm64")
    when {
        os.startsWith("mac") && arm -> "macos-arm64"
        os.contains("linux") -> if (arm) "linux-aarch64" else "linux-x86_64"
        os.contains("windows") && !arm -> "windows-x86_64"
        else -> null
    }
}

tasks.withType<JavaCompile>().configureEach { options.compilerArgs.addAll(listOf("-Xlint:all,-processing,-serial,-restricted", "-Werror")) }

tasks.test {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    hostPlatform?.let { classpath += files(fetchTasks.getValue(it)) }
    inputs.property("litertLibraryPath", providers.environmentVariable("LITERT_LIBRARY_PATH").orElse(""))
    // Optional real-model check: a directory of <name>.tflite + <name>.in.bin + <name>.ref.bin (see BigModelTest).
    val big = providers.gradleProperty("bigModels").orElse("")
    inputs.property("bigModels", big)
    systemProperty("litert.bigModels", big.get())
    testLogging { events("passed", "failed", "skipped"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}

// Runtime classpath as plain files, for running outside Gradle.
tasks.register<Sync>("installLibs") {
    group = "litert"
    from(tasks.jar, configurations.testRuntimeClasspath.map { c -> c.filter { it.name.endsWith(".jar") } })
    into(layout.buildDirectory.dir("libs-all"))
}
