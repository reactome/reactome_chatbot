// The React-to-Me embeddings bundle, as a step of the Reactome release (spec 016,
// specs/016-embeddings-release-step/contracts/jenkins-job.md): built from the
// release's graph with the chatbot's own image, checked with the chatbot's own
// reader, and published once to the public embeddings location, where
// `./bin/embeddings_manager install` finds it.
//
// Thin, by rule: this file holds the stages and their order, credentials by id
// and what is archived. Every check and every request is
// deploy/release/embeddings.sh, which a stage only runs; it sends no mail, and
// names no host, address, account, role or path. Its parameters are a person's
// acceptance of a checked drop, which the script reads by name. S3 is written
// with the release server's own role, so no AWS credential is named here. The
// OpenAI key is read by the script from the server's chatbot .env file, whose
// path Jenkins sets on the job or its folder as CHATBOT_ENV_FILE: never here.
// tests/deploy/test_jenkinsfile.py holds the file to this.

import org.reactome.release.jenkins.utilities.Utilities

// The release's shared library (release-jenkins-utils), as the other release
// steps use it: the release number from this job's folder, and the check that
// the graph database step succeeded.
def utils = new Utilities()

pipeline {
  agent any

  options {
    disableConcurrentBuilds()
  }

  // Empty unless a person sets them. Read by deploy/release/embeddings.sh from
  // the environment, by name (research R13): they last one run, never stored.
  parameters {
    string(name: 'ACCEPT_DROP', defaultValue: '', description: 'Collections whose drop against the previous release a person has looked at and accepts, comma-separated, or all. Empty: a drop fails the check.')
    string(name: 'ACCEPT_DROP_REASON', defaultValue: '', description: 'Why the drop is right. Required with ACCEPT_DROP; recorded in the check report with who started the run.')
  }

  stages {
    stage('Check graph step') {
      steps {
        script {
          utils.checkUpstreamBuildsSucceeded('GenerateGraphDatabase')
          env.RELEASE = utils.getReleaseVersion()
          env.STARTED_BY = currentBuild.getBuildCauses()*.shortDescription.join('; ')
        }
      }
    }

    // The image of this commit, the disk, and a bundle not yet published: each
    // stops the run before anything is paid for.
    stage('Preflight') {
      steps {
        sh 'deploy/release/embeddings.sh preflight "$RELEASE"'
      }
    }

    stage('Build') {
      steps {
        withCredentials([
          usernamePassword(credentialsId: 'neo4jUsernamePassword', usernameVariable: 'NEO4J_USERNAME', passwordVariable: 'NEO4J_PASSWORD')
        ]) {
          sh 'deploy/release/embeddings.sh build "$RELEASE"'
        }
      }
    }

    stage('Check') {
      steps {
        sh 'deploy/release/embeddings.sh check "$RELEASE"'
      }
    }

    // Checks again itself, then writes only if nothing is at the key.
    stage('Publish') {
      steps {
        sh 'deploy/release/embeddings.sh publish "$RELEASE"'
      }
    }
  }

  post {
    always {
      archiveArtifacts artifacts: 'embeddings-run/*.json, embeddings-run/**/manifest.json', allowEmptyArchive: true
    }
  }
}
